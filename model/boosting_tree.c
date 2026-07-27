#include "boosting_tree.h"

static void shuffle_indices(int* indices, int n, unsigned int seed) {
    srand(seed);
    for (int i = n - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        int temp = indices[i];
        indices[i] = indices[j];
        indices[j] = temp;
    }
}

static double compute_weighted_error(double* predictions, int* y, double* weights, int n_samples) {
    double error = 0.0;
    for (int i = 0; i < n_samples; ++i) {
        int true_label = (y[i] == 1) ? 1 : -1;
        if (predictions[i] * true_label < 0) {
            error += weights[i];
        }
    }
    return error;
}

DenseMatrix* create_dense_matrix(int n_samples, int n_features) {
    if (n_samples <= 0 || n_features <= 0) {
        fprintf(stderr, "Error: Invalid matrix dimensions (%d x %d)\n", n_samples, n_features);
        return NULL;
    }

    DenseMatrix* mat = (DenseMatrix*)malloc(sizeof(DenseMatrix));
    if (!mat) {
        fprintf(stderr, "Error: Failed to allocate DenseMatrix structure\n");
        return NULL;
    }

    mat->data = (double*)malloc((size_t)n_samples * n_features * sizeof(double));
    if (!mat->data) {
        fprintf(stderr, "Error: Failed to allocate matrix data (%d x %d)\n", n_samples, n_features);
        free(mat);
        return NULL;
    }

    mat->n_samples = n_samples;
    mat->n_features = n_features;
    return mat;
}

void free_dense_matrix(DenseMatrix* mat) {
    if (!mat) return;
    free(mat->data);
    free(mat);
}

void set_matrix_value(DenseMatrix* mat, int row, int col, double value) {
    if (!mat || !mat->data) {
        fprintf(stderr, "Error: NULL matrix in set_matrix_value\n");
        return;
    }
    if (row < 0 || row >= mat->n_samples || col < 0 || col >= mat->n_features) {
        fprintf(stderr, "Error: Matrix index out of bounds [%d,%d] in [%d x %d]\n",
                row, col, mat->n_samples, mat->n_features);
        return;
    }
    mat->data[row * mat->n_features + col] = value;
}

double get_matrix_value(DenseMatrix* mat, int row, int col) {
    if (!mat || !mat->data) {
        fprintf(stderr, "Error: NULL matrix in get_matrix_value\n");
        return 0.0;
    }
    if (row < 0 || row >= mat->n_samples || col < 0 || col >= mat->n_features) {
        fprintf(stderr, "Error: Matrix index out of bounds [%d,%d] in [%d x %d]\n",
                row, col, mat->n_samples, mat->n_features);
        return 0.0;
    }
    return mat->data[row * mat->n_features + col];
}

BoostingTree* create_boosting_tree(int n_features, int n_estimators) {
    if (n_features <= 0) {
        fprintf(stderr, "Error: n_features must be positive\n");
        return NULL;
    }
    if (n_estimators <= 0) {
        fprintf(stderr, "Error: n_estimators must be positive\n");
        return NULL;
    }

    BoostingTree* bt = (BoostingTree*)malloc(sizeof(BoostingTree));
    if (!bt) {
        fprintf(stderr, "Error: Failed to allocate BoostingTree structure\n");
        return NULL;
    }

    bt->n_features = n_features;
    bt->n_estimators = n_estimators;
    bt->actual_n_estimators = 0;
    bt->learning_rate = DEFAULT_LEARNING_RATE;
    bt->max_features = n_features;
    bt->n_bins = DEFAULT_N_BINS;
    bt->histograms = NULL;
    bt->feature_mins = NULL;
    bt->feature_maxs = NULL;
    bt->min_split_gain = DEFAULT_MIN_SPLIT_GAIN;
    bt->early_stopping_rounds = DEFAULT_EARLY_STOPPING_ROUNDS;
    bt->random_seed = (unsigned int)time(NULL);
    bt->is_trained = false;

    bt->stumps = (DecisionStump*)malloc(n_estimators * sizeof(DecisionStump));
    if (!bt->stumps) {
        fprintf(stderr, "Error: Failed to allocate stumps array\n");
        free(bt);
        return NULL;
    }
    memset(bt->stumps, 0, n_estimators * sizeof(DecisionStump));

    bt->validation_scores = (double*)calloc(n_estimators, sizeof(double));
    if (!bt->validation_scores) {
        fprintf(stderr, "Error: Failed to allocate validation_scores array\n");
        free(bt->stumps);
        free(bt);
        return NULL;
    }

    return bt;
}

void set_boosting_tree_params(BoostingTree* bt, double learning_rate, int max_features,
                             int n_bins, double min_split_gain, int early_stopping_rounds) {
    if (!bt) {
        fprintf(stderr, "Error: NULL BoostingTree in set_boosting_tree_params\n");
        return;
    }

    bt->learning_rate = (learning_rate > 0 && learning_rate <= 1.0) ? learning_rate : DEFAULT_LEARNING_RATE;
    bt->max_features = (max_features > 0 && max_features <= bt->n_features) ? max_features : bt->n_features;
    bt->n_bins = (n_bins >= 2) ? n_bins : DEFAULT_N_BINS;
    bt->min_split_gain = (min_split_gain >= 0) ? min_split_gain : DEFAULT_MIN_SPLIT_GAIN;
    bt->early_stopping_rounds = (early_stopping_rounds > 0) ? early_stopping_rounds : DEFAULT_EARLY_STOPPING_ROUNDS;
}

static int precompute_feature_bounds(BoostingTree* bt, DenseMatrix* X, int n_samples) {
    if (!bt || !X) return -1;

    bt->feature_mins = (double*)malloc(bt->n_features * sizeof(double));
    bt->feature_maxs = (double*)malloc(bt->n_features * sizeof(double));

    if (!bt->feature_mins || !bt->feature_maxs) {
        fprintf(stderr, "Error: Failed to allocate feature bounds\n");
        free(bt->feature_mins);
        free(bt->feature_maxs);
        bt->feature_mins = NULL;
        bt->feature_maxs = NULL;
        return -1;
    }

    for (int j = 0; j < bt->n_features; ++j) {
        bt->feature_mins[j] = get_matrix_value(X, 0, j);
        bt->feature_maxs[j] = get_matrix_value(X, 0, j);

        for (int i = 1; i < n_samples; ++i) {
            double val = get_matrix_value(X, i, j);
            if (val < bt->feature_mins[j]) bt->feature_mins[j] = val;
            if (val > bt->feature_maxs[j]) bt->feature_maxs[j] = val;
        }
    }

    return 0;
}

static int build_histograms(BoostingTree* bt, DenseMatrix* X, double* weights, int n_samples) {
    if (!bt || !X || !weights) return -1;

    bt->histograms = (double**)malloc(bt->n_features * sizeof(double*));
    if (!bt->histograms) {
        fprintf(stderr, "Error: Failed to allocate histograms array\n");
        return -1;
    }

    for (int j = 0; j < bt->n_features; ++j) {
        bt->histograms[j] = (double*)calloc(bt->n_bins * 3, sizeof(double));
        if (!bt->histograms[j]) {
            fprintf(stderr, "Error: Failed to allocate histogram for feature %d\n", j);
            for (int k = 0; k < j; ++k) free(bt->histograms[k]);
            free(bt->histograms);
            bt->histograms = NULL;
            return -1;
        }
    }

    for (int i = 0; i < n_samples; ++i) {
        for (int j = 0; j < bt->n_features; ++j) {
            double val = get_matrix_value(X, i, j);
            double range = bt->feature_maxs[j] - bt->feature_mins[j];
            double bin_width = (range > EPSILON) ? range / bt->n_bins : 1.0;

            int bin_idx = (int)((val - bt->feature_mins[j]) / bin_width);
            if (bin_idx < 0) bin_idx = 0;
            if (bin_idx >= bt->n_bins) bin_idx = bt->n_bins - 1;

            bt->histograms[j][bin_idx * 3] += val * weights[i];
            bt->histograms[j][bin_idx * 3 + 1] += weights[i];
            bt->histograms[j][bin_idx * 3 + 2] += 1.0;
        }
    }

    return 0;
}

static void find_best_split(BoostingTree* bt, DenseMatrix* X, int* y, double* weights,
                           int n_samples, DecisionStump* best_stump) {
    if (!bt || !X || !y || !weights || !best_stump) {
        fprintf(stderr, "Error: NULL pointer in find_best_split\n");
        return;
    }

    int n_features = bt->n_features;
    double min_error = 1.0;
    double sum_weights = 0.0;

    for (int i = 0; i < n_samples; ++i) {
        sum_weights += weights[i];
    }

    if (sum_weights <= EPSILON) {
        fprintf(stderr, "Error: Sum of weights is zero or negative\n");
        return;
    }

    int* feature_indices = (int*)malloc(n_features * sizeof(int));
    if (!feature_indices) {
        fprintf(stderr, "Error: Failed to allocate feature_indices\n");
        return;
    }
    for (int i = 0; i < n_features; ++i) feature_indices[i] = i;

    shuffle_indices(feature_indices, n_features, bt->random_seed);

    int features_to_use = (bt->max_features < n_features) ? bt->max_features : n_features;

    for (int i = 0; i < features_to_use; ++i) {
        int feature_idx = feature_indices[i];
        double min_val = bt->feature_mins[feature_idx];
        double max_val = bt->feature_maxs[feature_idx];
        double range = max_val - min_val;
        double bin_width = (range > EPSILON) ? range / bt->n_bins : 1.0;

        for (int bin_idx = 0; bin_idx < bt->n_bins - 1; ++bin_idx) {
            double threshold = min_val + (bin_idx + 1) * bin_width;

            for (int polarity = 0; polarity < 2; ++polarity) {
                double left_value = (polarity == 0) ? 1.0 : -1.0;
                double right_value = (polarity == 0) ? -1.0 : 1.0;

                double error = 0.0;
                for (int j = 0; j < n_samples; ++j) {
                    double val = get_matrix_value(X, j, feature_idx);
                    double prediction = (val < threshold) ? left_value : right_value;
                    int true_label = (y[j] == 1) ? 1 : -1;

                    if (prediction * true_label < 0) {
                        error += weights[j];
                    }
                }

                if (error < min_error) {
                    min_error = error;
                    best_stump->feature_index = feature_idx;
                    best_stump->threshold = threshold;
                    best_stump->left_value = left_value;
                    best_stump->right_value = right_value;
                    best_stump->error = error;
                }
            }
        }
    }

    free(feature_indices);

    double error_rate = min_error / sum_weights;
    double eps = EPSILON;
    best_stump->alpha = 0.5 * log((1.0 - error_rate + eps) / (error_rate + eps));
    best_stump->split_gain = 0.5 - error_rate;
}

static double evaluate_on_validation(BoostingTree* bt, DenseMatrix* X_val, int* y_val,
                                     int n_val, int current_estimators) {
    if (!bt || !X_val || !y_val || n_val <= 0) return 0.0;

    int correct = 0;

    for (int i = 0; i < n_val; ++i) {
        double prediction = 0.0;

        for (int j = 0; j < current_estimators; ++j) {
            DecisionStump* stump = &bt->stumps[j];
            double val = get_matrix_value(X_val, i, stump->feature_index);
            double stump_pred = (val < stump->threshold) ? stump->left_value : stump->right_value;
            prediction += stump->alpha * stump_pred;
        }

        if ((prediction >= 0) == (y_val[i] == 1)) {
            correct++;
        }
    }

    return (double)correct / n_val;
}

void fit_boosting_tree(BoostingTree* bt, DenseMatrix* X, int* y, int n_samples,
                      DenseMatrix* X_val, int* y_val, int n_val) {
    if (!bt || !X || !y || n_samples <= 0) {
        fprintf(stderr, "Error: Invalid input to fit_boosting_tree\n");
        return;
    }

    if (!bt->stumps) {
        fprintf(stderr, "Error: Model stumps array is NULL\n");
        return;
    }

    if (precompute_feature_bounds(bt, X, n_samples) != 0) {
        fprintf(stderr, "Error: Failed to precompute feature bounds\n");
        return;
    }

    double* weights = (double*)malloc(n_samples * sizeof(double));
    if (!weights) {
        fprintf(stderr, "Error: Failed to allocate weights array\n");
        return;
    }
    for (int i = 0; i < n_samples; ++i) {
        weights[i] = 1.0 / n_samples;
    }

    if (build_histograms(bt, X, weights, n_samples) != 0) {
        fprintf(stderr, "Error: Failed to build histograms\n");
        free(weights);
        return;
    }

    int best_round = 0;
    double best_score = 0.0;
    int no_improvement_rounds = 0;
    int actual_estimators = 0;

    for (int i = 0; i < bt->n_estimators; ++i) {
        DecisionStump* stump = &bt->stumps[i];

        find_best_split(bt, X, y, weights, n_samples, stump);

        if (stump->split_gain < bt->min_split_gain) {
            printf("Early stopping: Split gain %.6f below threshold %.6f at estimator %d\n",
                   stump->split_gain, bt->min_split_gain, i + 1);
            break;
        }

        actual_estimators = i + 1;

        if (X_val && y_val && n_val > 0) {
            bt->validation_scores[i] = evaluate_on_validation(bt, X_val, y_val, n_val, actual_estimators);

            if (bt->validation_scores[i] > best_score) {
                best_score = bt->validation_scores[i];
                best_round = i;
                no_improvement_rounds = 0;
            } else {
                no_improvement_rounds++;
                if (no_improvement_rounds >= bt->early_stopping_rounds) {
                    printf("Early stopping: No improvement for %d rounds at estimator %d\n",
                           no_improvement_rounds, i + 1);
                    actual_estimators = best_round + 1;
                    break;
                }
            }
        }

        double sum_weights = 0.0;
        for (int j = 0; j < n_samples; ++j) {
            double val = get_matrix_value(X, j, stump->feature_index);
            double pred = (val < stump->threshold) ? stump->left_value : stump->right_value;
            int true_label = (y[j] == 1) ? 1 : -1;

            weights[j] *= exp(-stump->alpha * true_label * pred);
            sum_weights += weights[j];
        }

        for (int j = 0; j < n_samples; ++j) {
            weights[j] /= sum_weights;
        }

        if (i % 10 == 0 || i == bt->n_estimators - 1) {
            printf("Training estimator %d/%d, error=%.6f, alpha=%.6f",
                   i + 1, bt->n_estimators, stump->error, stump->alpha);
            if (X_val && y_val && n_val > 0) {
                printf(", validation_accuracy=%.4f", bt->validation_scores[i]);
            }
            printf("\n");
        }
    }

    free(weights);

    bt->actual_n_estimators = actual_estimators;
    bt->is_trained = true;

    printf("Training completed with %d estimators\n", actual_estimators);
}

int predict_boosting_tree(BoostingTree* bt, double* x) {
    if (!bt || !x) {
        fprintf(stderr, "Error: NULL pointer in predict_boosting_tree\n");
        return -1;
    }

    if (!bt->is_trained || !bt->stumps) {
        fprintf(stderr, "Error: Model not trained\n");
        return -1;
    }

    double prediction = 0.0;
    int n_estimators = bt->actual_n_estimators > 0 ? bt->actual_n_estimators : bt->n_estimators;

    for (int i = 0; i < n_estimators; ++i) {
        DecisionStump* stump = &bt->stumps[i];
        double stump_prediction = (x[stump->feature_index] < stump->threshold) ?
                                 stump->left_value : stump->right_value;
        prediction += stump->alpha * stump_prediction;
    }

    return (prediction >= 0) ? 1 : 0;
}

int* predict_batch_boosting_tree(BoostingTree* bt, DenseMatrix* X) {
    if (!bt || !X) {
        fprintf(stderr, "Error: NULL pointer in predict_batch_boosting_tree\n");
        return NULL;
    }

    int n_samples = X->n_samples;
    int* predictions = (int*)malloc(n_samples * sizeof(int));
    if (!predictions) {
        fprintf(stderr, "Error: Failed to allocate predictions array\n");
        return NULL;
    }

    for (int i = 0; i < n_samples; ++i) {
        double* x = &X->data[i * X->n_features];
        predictions[i] = predict_boosting_tree(bt, x);
    }

    return predictions;
}

void free_boosting_tree(BoostingTree* bt) {
    if (!bt) return;

    free(bt->stumps);

    if (bt->histograms) {
        for (int i = 0; i < bt->n_features; ++i) {
            free(bt->histograms[i]);
        }
        free(bt->histograms);
    }

    free(bt->feature_mins);
    free(bt->feature_maxs);
    free(bt->validation_scores);
    free(bt);
}

void cross_validate_boosting_tree(BoostingTree* bt, DenseMatrix* X, int* y, int n_samples, int k_folds) {
    if (!bt || !X || !y || n_samples <= 0 || k_folds <= 1) {
        fprintf(stderr, "Error: Invalid input to cross_validate_boosting_tree\n");
        return;
    }
    
    FILE* log_file = fopen("log\\bt_cv_results.log", "w");
    if (!log_file) {
        fprintf(stderr, "Warning: Failed to open log file log\\bt_cv_results.log for writing\n");
    }
    
    int fold_size = n_samples / k_folds;
    int* all_indices = (int*)malloc(n_samples * sizeof(int));
    if (!all_indices) {
        fprintf(stderr, "Error: Failed to allocate indices\n");
        if (log_file) fclose(log_file);
        return;
    }
    for (int i = 0; i < n_samples; ++i) all_indices[i] = i;
    shuffle_indices(all_indices, n_samples, bt->random_seed);

    int** fold_assignments = (int**)malloc(k_folds * sizeof(int*));
    int* fold_sizes = (int*)calloc(k_folds, sizeof(int));
    if (!fold_assignments || !fold_sizes) {
        fprintf(stderr, "Error: Failed to allocate fold data\n");
        free(all_indices);
        free(fold_assignments);
        free(fold_sizes);
        if (log_file) fclose(log_file);
        return;
    }

    for (int i = 0; i < n_samples; ++i) {
        int fold_idx = i / fold_size;
        if (fold_idx >= k_folds) fold_idx = k_folds - 1;
        fold_sizes[fold_idx]++;
    }

    for (int f = 0; f < k_folds; ++f) {
        fold_assignments[f] = (int*)malloc(fold_sizes[f] * sizeof(int));
        if (!fold_assignments[f]) {
            fprintf(stderr, "Error: Failed to allocate fold %d\n", f);
            for (int ff = 0; ff < f; ++ff) free(fold_assignments[ff]);
            free(fold_assignments);
            free(fold_sizes);
            free(all_indices);
            if (log_file) fclose(log_file);
            return;
        }
    }

    int* fold_counters = (int*)calloc(k_folds, sizeof(int));
    for (int i = 0; i < n_samples; ++i) {
        int fold_idx = i / fold_size;
        if (fold_idx >= k_folds) fold_idx = k_folds - 1;
        fold_assignments[fold_idx][fold_counters[fold_idx]++] = all_indices[i];
    }

    double* fold_accuracies = (double*)malloc(k_folds * sizeof(double));
    double* fold_precisions = (double*)malloc(k_folds * sizeof(double));
    double* fold_recalls = (double*)malloc(k_folds * sizeof(double));
    double* fold_f1s = (double*)malloc(k_folds * sizeof(double));
    int total_correct = 0;
    int total_samples = 0;

    if (!fold_accuracies || !fold_precisions || !fold_recalls || !fold_f1s) {
        fprintf(stderr, "Error: Failed to allocate fold metrics arrays\n");
        free(all_indices);
        free(fold_assignments);
        free(fold_sizes);
        free(fold_counters);
        free(fold_accuracies);
        free(fold_precisions);
        free(fold_recalls);
        free(fold_f1s);
        if (log_file) fclose(log_file);
        return;
    }
    
    for (int fold = 0; fold < k_folds; ++fold) {
        int n_train = 0, n_val = fold_sizes[fold];

        for (int f = 0; f < k_folds; ++f) {
            if (f != fold) n_train += fold_sizes[f];
        }

        DenseMatrix* X_train = create_dense_matrix(n_train, bt->n_features);
        int* y_train = (int*)malloc(n_train * sizeof(int));
        DenseMatrix* X_val = create_dense_matrix(n_val, bt->n_features);
        int* y_val = (int*)malloc(n_val * sizeof(int));

        if (!X_train || !y_train || !X_val || !y_val) {
            fprintf(stderr, "Error: Memory allocation failed in fold %d\n", fold);
            if (X_train) free_dense_matrix(X_train);
            if (y_train) free(y_train);
            if (X_val) free_dense_matrix(X_val);
            if (y_val) free(y_val);
            continue;
        }

        int train_idx = 0, val_idx = 0;
        for (int f = 0; f < k_folds; ++f) {
            for (int i = 0; i < fold_sizes[f]; ++i) {
                int sample_idx = fold_assignments[f][i];
                if (f == fold) {
                    for (int j = 0; j < bt->n_features; ++j) {
                        set_matrix_value(X_val, val_idx, j, get_matrix_value(X, sample_idx, j));
                    }
                    y_val[val_idx] = y[sample_idx];
                    val_idx++;
                } else {
                    for (int j = 0; j < bt->n_features; ++j) {
                        set_matrix_value(X_train, train_idx, j, get_matrix_value(X, sample_idx, j));
                    }
                    y_train[train_idx] = y[sample_idx];
                    train_idx++;
                }
            }
        }

        BoostingTree* cloned = create_boosting_tree(bt->n_features, bt->n_estimators);
        if (!cloned) {
            fprintf(stderr, "Error: Failed to create cloned model for fold %d\n", fold);
            free_dense_matrix(X_train);
            free(y_train);
            free_dense_matrix(X_val);
            free(y_val);
            continue;
        }

        cloned->learning_rate = bt->learning_rate;
        cloned->max_features = bt->max_features;
        cloned->n_bins = bt->n_bins;
        cloned->min_split_gain = bt->min_split_gain;
        cloned->early_stopping_rounds = bt->early_stopping_rounds;
        cloned->random_seed = bt->random_seed + fold + 1;

        fit_boosting_tree(cloned, X_train, y_train, n_train, NULL, NULL, 0);

        int correct = 0;
        int fp = 0, fn = 0, tn = 0, tp = 0;
        for (int i = 0; i < n_val; ++i) {
            double* sample = &X_val->data[i * X_val->n_features];
            int pred = predict_boosting_tree(cloned, sample);
            if (pred == y_val[i]) {
                correct++;
                if (pred == 1) tp++;
                else tn++;
            } else {
                if (pred == 1) fp++;
                else fn++;
            }
        }

        double accuracy = (n_val > 0) ? (double)correct / n_val : 0.0;
        double precision = (tp + fp > 0) ? (double)tp / (tp + fp) : 0.0;
        double recall = (tp + fn > 0) ? (double)tp / (tp + fn) : 0.0;
        double f1 = (precision + recall > 0) ? 2 * precision * recall / (precision + recall) : 0.0;
        
        fold_accuracies[fold] = accuracy;
        fold_precisions[fold] = precision;
        fold_recalls[fold] = recall;
        fold_f1s[fold] = f1;
        total_correct += correct;
        total_samples += n_val;

        printf("Fold %d - Accuracy: %.4f, Precision: %.4f, Recall: %.4f, F1: %.4f (TP:%d TN:%d FP:%d FN:%d)\n",
               fold, accuracy, precision, recall, f1, tp, tn, fp, fn);
        
        if (log_file) {
            fprintf(log_file, "Fold %d - Accuracy: %.4f, Precision: %.4f, Recall: %.4f, F1: %.4f (TP:%d TN:%d FP:%d FN:%d)\n",
                    fold, accuracy, precision, recall, f1, tp, tn, fp, fn);
        }

        free_boosting_tree(cloned);
        free_dense_matrix(X_train);
        free(y_train);
        free_dense_matrix(X_val);
        free(y_val);
    }

    for (int f = 0; f < k_folds; ++f) {
        free(fold_assignments[f]);
    }
    free(fold_assignments);
    free(fold_sizes);
    free(fold_counters);
    free(all_indices);

    double mean_accuracy = (total_samples > 0) ? (double)total_correct / total_samples : 0.0;
    double mean_precision = 0.0, mean_recall = 0.0, mean_f1 = 0.0;
    for (int f = 0; f < k_folds; ++f) {
        mean_precision += fold_precisions[f];
        mean_recall += fold_recalls[f];
        mean_f1 += fold_f1s[f];
    }
    mean_precision /= k_folds;
    mean_recall /= k_folds;
    mean_f1 /= k_folds;

    double std_acc = 0.0, std_precision = 0.0, std_recall = 0.0, std_f1 = 0.0;
    for (int f = 0; f < k_folds; ++f) {
        std_acc += (fold_accuracies[f] - mean_accuracy) * (fold_accuracies[f] - mean_accuracy);
        std_precision += (fold_precisions[f] - mean_precision) * (fold_precisions[f] - mean_precision);
        std_recall += (fold_recalls[f] - mean_recall) * (fold_recalls[f] - mean_recall);
        std_f1 += (fold_f1s[f] - mean_f1) * (fold_f1s[f] - mean_f1);
    }
    std_acc = sqrt(std_acc / k_folds);
    std_precision = sqrt(std_precision / k_folds);
    std_recall = sqrt(std_recall / k_folds);
    std_f1 = sqrt(std_f1 / k_folds);

    printf("\n=== Boosting Tree Cross-Validation Summary ===\n");
    printf("Mean Accuracy: %.4f (+/- %.4f)\n", mean_accuracy, std_acc);
    printf("Mean Precision: %.4f (+/- %.4f)\n", mean_precision, std_precision);
    printf("Mean Recall: %.4f (+/- %.4f)\n", mean_recall, std_recall);
    printf("Mean F1 Score: %.4f (+/- %.4f)\n", mean_f1, std_f1);
    printf("Total Samples: %d, Correct: %d\n", total_samples, total_correct);
    
    if (log_file) {
        fprintf(log_file, "\n=== Boosting Tree Cross-Validation Summary ===\n");
        fprintf(log_file, "Mean Accuracy: %.4f (+/- %.4f)\n", mean_accuracy, std_acc);
        fprintf(log_file, "Mean Precision: %.4f (+/- %.4f)\n", mean_precision, std_precision);
        fprintf(log_file, "Mean Recall: %.4f (+/- %.4f)\n", mean_recall, std_recall);
        fprintf(log_file, "Mean F1 Score: %.4f (+/- %.4f)\n", mean_f1, std_f1);
        fprintf(log_file, "Total Samples: %d, Correct: %d\n", total_samples, total_correct);
        fprintf(log_file, "Cross-validation completed\n");
        fclose(log_file);
        printf("Cross-validation results saved to bt_cv_results.log\n");
    }

    free(fold_accuracies);
    free(fold_precisions);
    free(fold_recalls);
    free(fold_f1s);
}

void save_boosting_tree(const BoostingTree* bt, const char* filename) {
    if (!bt || !filename) {
        fprintf(stderr, "Error: NULL pointer in save_boosting_tree\n");
        return;
    }

    FILE* fp = fopen(filename, "wb");
    if (!fp) {
        perror("Error: Failed to open file for writing");
        return;
    }

    fwrite(&bt->n_features, sizeof(int), 1, fp);
    fwrite(&bt->actual_n_estimators, sizeof(int), 1, fp);
    fwrite(&bt->learning_rate, sizeof(double), 1, fp);

    int n_estimators = bt->actual_n_estimators > 0 ? bt->actual_n_estimators : bt->n_estimators;

    for (int i = 0; i < n_estimators; ++i) {
        DecisionStump* stump = &bt->stumps[i];
        fwrite(&stump->feature_index, sizeof(int), 1, fp);
        fwrite(&stump->threshold, sizeof(double), 1, fp);
        fwrite(&stump->left_value, sizeof(double), 1, fp);
        fwrite(&stump->right_value, sizeof(double), 1, fp);
        fwrite(&stump->alpha, sizeof(double), 1, fp);
    }

    fclose(fp);
    printf("Model saved to %s (%d estimators)\n", filename, n_estimators);
}

BoostingTree* load_boosting_tree(const char* filename) {
    if (!filename) {
        fprintf(stderr, "Error: NULL filename in load_boosting_tree\n");
        return NULL;
    }

    FILE* fp = fopen(filename, "rb");
    if (!fp) {
        perror("Error: Failed to open model file");
        return NULL;
    }

    int n_features, n_estimators;
    double learning_rate;

    if (fread(&n_features, sizeof(int), 1, fp) != 1 ||
        fread(&n_estimators, sizeof(int), 1, fp) != 1 ||
        fread(&learning_rate, sizeof(double), 1, fp) != 1) {
        fprintf(stderr, "Error: Failed to read model header\n");
        fclose(fp);
        return NULL;
    }

    BoostingTree* bt = create_boosting_tree(n_features, n_estimators);
    if (!bt) {
        fclose(fp);
        return NULL;
    }

    bt->actual_n_estimators = n_estimators;
    bt->learning_rate = learning_rate;

    for (int i = 0; i < n_estimators; ++i) {
        DecisionStump* stump = &bt->stumps[i];
        if (fread(&stump->feature_index, sizeof(int), 1, fp) != 1 ||
            fread(&stump->threshold, sizeof(double), 1, fp) != 1 ||
            fread(&stump->left_value, sizeof(double), 1, fp) != 1 ||
            fread(&stump->right_value, sizeof(double), 1, fp) != 1 ||
            fread(&stump->alpha, sizeof(double), 1, fp) != 1) {
            fprintf(stderr, "Error: Failed to read stump %d\n", i);
            free_boosting_tree(bt);
            fclose(fp);
            return NULL;
        }
    }

    bt->is_trained = true;

    fclose(fp);
    printf("Model loaded from %s (%d estimators)\n", filename, n_estimators);
    return bt;
}