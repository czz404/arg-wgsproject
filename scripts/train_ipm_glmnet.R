#!/usr/bin/env Rscript

suppressWarnings(suppressMessages(library(glmnet)))

usage <- function() {
  stop(
    paste(
      "Usage: train_ipm_glmnet.R <presence_tsv> <split_tsv> <outdir>",
      "[--seed 42] [--nfolds 5] [--standardize true] [--label-column imipenem]",
      sep = " "
    )
  )
}

parse_args <- function(args) {
  opts <- list(
    seed = 42,
    nfolds = 5,
    standardize = TRUE,
    label_column = "imipenem",
    positional = character()
  )
  i <- 1
  while (i <= length(args)) {
    arg <- args[[i]]
    if (arg == "--seed") {
      i <- i + 1
      if (i > length(args)) usage()
      opts$seed <- as.integer(args[[i]])
    } else if (arg == "--nfolds") {
      i <- i + 1
      if (i > length(args)) usage()
      opts$nfolds <- as.integer(args[[i]])
    } else if (arg == "--standardize") {
      i <- i + 1
      if (i > length(args)) usage()
      opts$standardize <- tolower(args[[i]]) %in% c("1", "true", "yes", "y")
    } else if (arg == "--label-column") {
      i <- i + 1
      if (i > length(args)) usage()
      opts$label_column <- args[[i]]
    } else if (startsWith(arg, "--")) {
      stop(paste("Unknown option:", arg))
    } else {
      opts$positional <- c(opts$positional, arg)
    }
    i <- i + 1
  }
  if (length(opts$positional) != 3) usage()
  opts
}

read_tsv <- function(path, col_classes = NA) {
  read.delim(path, sep = "\t", header = TRUE, check.names = FALSE, stringsAsFactors = FALSE, colClasses = col_classes)
}

safe_divide <- function(num, denom) {
  ifelse(denom == 0, NA_real_, num / denom)
}

manual_auc <- function(labels, scores) {
  ranks <- rank(scores, ties.method = "average")
  pos <- labels == 1
  n_pos <- sum(pos)
  n_neg <- sum(!pos)
  if (n_pos == 0 || n_neg == 0) {
    return(NA_real_)
  }
  (sum(ranks[pos]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
}

classification_metrics <- function(labels, scores, threshold = 0.5) {
  predictions <- ifelse(scores >= threshold, 1, 0)
  tp <- sum(labels == 1 & predictions == 1)
  tn <- sum(labels == 0 & predictions == 0)
  fp <- sum(labels == 0 & predictions == 1)
  fn <- sum(labels == 1 & predictions == 0)

  data.frame(
    auc = manual_auc(labels, scores),
    accuracy = safe_divide(tp + tn, length(labels)),
    sensitivity = safe_divide(tp, tp + fn),
    specificity = safe_divide(tn, tn + fp),
    precision = safe_divide(tp, tp + fp),
    f1 = safe_divide(2 * tp, 2 * tp + fp + fn),
    me = safe_divide(fp, tn + fp),
    vme = safe_divide(fn, tp + fn),
    tp = tp,
    tn = tn,
    fp = fp,
    fn = fn
  )
}

stratified_foldid <- function(labels, nfolds, seed) {
  class_counts <- table(labels)
  if (length(class_counts) != 2) {
    stop("Training split must contain exactly two labels.")
  }
  if (nfolds > min(class_counts)) {
    stop(paste("nfolds exceeds the smaller class count:", min(class_counts)))
  }
  set.seed(seed)
  foldid <- integer(length(labels))
  for (label in sort(unique(labels))) {
    idx <- sample(which(labels == label))
    foldid[idx] <- rep(seq_len(nfolds), length.out = length(idx))
  }
  foldid
}

write_coefficients <- function(fit, lambda_name, outdir) {
  coef_mat <- as.matrix(coef(fit, s = lambda_name))
  coef_df <- data.frame(
    feature = rownames(coef_mat),
    coefficient = as.numeric(coef_mat[, 1]),
    stringsAsFactors = FALSE
  )
  intercept <- coef_df[coef_df$feature == "(Intercept)", ]
  coef_df <- coef_df[coef_df$feature != "(Intercept)" & coef_df$coefficient != 0, ]
  coef_df$abs_coefficient <- abs(coef_df$coefficient)
  coef_df <- coef_df[order(coef_df$abs_coefficient, decreasing = TRUE), ]
  write.table(
    coef_df,
    file = file.path(outdir, paste0("coefficients_", lambda_name, ".tsv")),
    sep = "\t",
    quote = FALSE,
    row.names = FALSE
  )
  intercept
}

args <- parse_args(commandArgs(trailingOnly = TRUE))
presence_tsv <- args$positional[[1]]
split_tsv <- args$positional[[2]]
outdir <- args$positional[[3]]
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

# Keep sample identifiers as text, including leading zeroes.
presence <- read_tsv(presence_tsv, c(strain_id = "character"))
split_df <- read_tsv(split_tsv, c(strain_id = "character"))
for (data in list(presence, split_df)) {
  ids <- data$strain_id
  if (is.null(ids) || anyNA(ids) || any(!nzchar(ids)) || any(ids != trimws(ids)) || anyDuplicated(ids)) {
    stop("Both tables require unique, nonempty strain_id values.")
  }
}
if (!setequal(presence$strain_id, split_df$strain_id)) {
  stop("Sample IDs differ between presence and split tables.")
}
if (!("split" %in% names(split_df)) || !all(split_df$split %in% c("train", "test"))) {
  stop("Expected a train or test assignment for every sample.")
}
if (args$label_column %in% intersect(names(presence), names(split_df))) {
  aligned <- match(presence$strain_id, split_df$strain_id)
  if (!identical(presence[[args$label_column]], split_df[[args$label_column]][aligned])) {
    stop("Conflicting sample labels in the presence and split tables.")
  }
}
presence$split <- NULL
split_cols <- c("strain_id", "split")
if (!(args$label_column %in% colnames(presence)) && args$label_column %in% colnames(split_df)) {
  split_cols <- c(split_cols, args$label_column)
}
merged <- merge(presence, split_df[, split_cols], by = "strain_id")
if (!(args$label_column %in% colnames(merged))) {
  stop(paste("Label column not found in merged table:", args$label_column))
}
merged <- merged[merged[[args$label_column]] %in% c("R", "S"), ]
merged$label <- ifelse(merged[[args$label_column]] == "R", 1, 0)

fixed_cols <- c(
  "strain_id",
  "model_drug",
  "model_label",
  "imipenem",
  "ceftazidime",
  "cefepime",
  "ciprofloxacin",
  "mlst", "source", "biosample", "bioproject", "isolation_country",
  "geographic_location", "assembly_found", "contig_count", "genome_length",
  "n50", "pass_basic_qc", "train_test_label", "phenotype",
  "download_source",
  "assembly_path",
  "split",
  "label"
)
feature_cols <- setdiff(colnames(merged), c(fixed_cols, args$label_column))
if (length(feature_cols) == 0) {
  stop("No feature columns found in presence matrix.")
}

train <- merged[merged$split == "train", ]
test <- merged[merged$split == "test", ]
if (nrow(train) == 0 || nrow(test) == 0) {
  stop("Both train and test splits must contain samples.")
}
if (length(unique(train$label)) != 2 || length(unique(test$label)) != 2) {
  stop("Both train and test splits must contain R and S labels.")
}

x_train <- as.matrix(train[, feature_cols])
y_train <- train$label
x_test <- as.matrix(test[, feature_cols])
y_test <- test$label
foldid <- stratified_foldid(y_train, args$nfolds, args$seed)

# This is the paper-aligned validation route: binomial glmnet with alpha=1.
# The Python script remains the no-R server default for fast smoke/repro runs.
fit <- cv.glmnet(
  x = x_train,
  y = y_train,
  family = "binomial",
  alpha = 1,
  foldid = foldid,
  type.measure = "auc",
  standardize = args$standardize
)

metric_rows <- list()
prediction_rows <- list()
intercepts <- list()
for (lambda_name in c("lambda.min", "lambda.1se")) {
  train_scores <- as.numeric(predict(fit, newx = x_train, s = lambda_name, type = "response"))
  test_scores <- as.numeric(predict(fit, newx = x_test, s = lambda_name, type = "response"))
  test_pred <- ifelse(test_scores >= 0.5, 1, 0)

  train_metrics <- classification_metrics(y_train, train_scores)
  test_metrics <- classification_metrics(y_test, test_scores)
  metric_base <- data.frame(
    model_selection = c(lambda_name, lambda_name),
    split = c("train", "test"),
    n = c(nrow(train), nrow(test)),
    positives = c(sum(y_train == 1), sum(y_test == 1))
  )
  metric_rows[[lambda_name]] <- cbind(metric_base, rbind(train_metrics, test_metrics))
  prediction_rows[[lambda_name]] <- data.frame(
    model_selection = lambda_name,
    strain_id = test$strain_id,
    label_column = args$label_column,
    phenotype = test[[args$label_column]],
    label = y_test,
    score = test_scores,
    pred = test_pred,
    stringsAsFactors = FALSE
  )
  intercepts[[lambda_name]] <- write_coefficients(fit, lambda_name, outdir)
}

metrics <- do.call(rbind, metric_rows)
predictions <- do.call(rbind, prediction_rows)
model_info <- data.frame(
  key = c(
    "seed",
    "nfolds",
    "standardize",
    "label_column",
    "lambda.min",
    "lambda.1se",
    "intercept.lambda.min",
    "intercept.lambda.1se"
  ),
  value = c(
    args$seed,
    args$nfolds,
    args$standardize,
    args$label_column,
    fit$lambda.min,
    fit$lambda.1se,
    intercepts[["lambda.min"]]$coefficient,
    intercepts[["lambda.1se"]]$coefficient
  )
)

write.table(metrics, file = file.path(outdir, "metrics.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(predictions, file = file.path(outdir, "test_predictions.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(model_info, file = file.path(outdir, "model_info.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
saveRDS(fit, file = file.path(outdir, "glmnet_cv_fit.rds"))

cat("Train rows:", nrow(train), "\n")
cat("Test rows:", nrow(test), "\n")
cat("Features:", length(feature_cols), "\n")
cat("Label column:", args$label_column, "\n")
cat("lambda.min non-zero coefficients:", nrow(read_tsv(file.path(outdir, "coefficients_lambda.min.tsv"))), "\n")
cat("lambda.1se non-zero coefficients:", nrow(read_tsv(file.path(outdir, "coefficients_lambda.1se.tsv"))), "\n")
cat("Outputs written to:", outdir, "\n")
