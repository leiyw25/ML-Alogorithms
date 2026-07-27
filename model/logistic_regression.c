#include "logistic_regression.h"
#include "data_utils.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double safe_normalize_value(double value, double min_val, double max_val) {
    double range = max_val - min_val;
    return (range > NORMALIZATION_RANGE_MIN) ?
           (value - min_val) / range :
           0.0;
}

static double compute_linear_output(const LogisticRegression* model, const double* x, int normalize_input) {
    double linear = model->bias;
    for (int j = 0; j < model->n_features; ++j) {
        double val = x[j];
        if (normalize_input && model->normalize) {
            val = safe_normalize_value(val, model->feature_min[j], model->feature_max[j]);
        }
        linear += model->weights[j] * val;
    }
    return linear;
}

static void shuffle_indices(int* indices, int n, unsigned int seed) {
    srand(seed);
    for (int i = n - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        int temp = indices[i];
        indices[i] = indices[j];
        indices[j] = temp;
    }
}

void normalize_train(LogisticRegression* model, double** X, int n_samples) {
    if (!model || !X || n_samples <= 0) return;

    // Allocate memory for feature_min and feature_max if not already allocated
    if (!model->feature_min) {
        model->feature_min = (double*)malloc(model->n_features * sizeof(double));
    }
    if (!model->feature_max) {
        model->feature_max = (double*)malloc(model->n_features * sizeof(double));
    }
    if (!model->feature_min || !model->feature_max) {
        fprintf(stderr, "Error: Failed to allocate memory for normalization\n");
        return;
    }

    for (int j = 0; j < model->n_features; ++j) {
        double min_val = X[0][j];
        double max_val = X[0][j];
        for (int i = 1; i < n_samples; ++i) {
            if (X[i][j] < min_val) min_val = X[i][j];
            if (X[i][j] > max_val) max_val = X[i][j];
        }
        model->feature_min[j] = min_val;
        model->feature_max[j] = max_val;
    }

    for (int i = 0; i < n_samples; ++i) {
        for (int j = 0; j < model->n_features; ++j) {
            X[i][j] = safe_normalize_value(X[i][j], model->feature_min[j], model->feature_max[j]);
        }
    }
}

LogisticRegression* create_model(int n_features) {
    if (n_features <= 0) {
        fprintf(stderr, "Error: n_features must be positive\n");
        return NULL;
    }

    LogisticRegression* model = (LogisticRegression*)malloc(sizeof(LogisticRegression));
    if (!model) {
        fprintf(stderr, "Error: Failed to allocate memory for model\n");
        return NULL;
    }

    model->n_features = n_features;
    model->weights = NULL;
    model->bias = 0.0;

    model->learning_rate = DEFAULT_LEARNING_RATE;
    model->max_iter = DEFAULT_MAX_ITER;
    model->lambda = DEFAULT_LAMBDA;
    model->regularization = REG_L2;
    model->optimizer = OPT_MINIBATCH;
    model->batch_size = DEFAULT_BATCH_SIZE;

    model->normalize = 0;
    model->feature_min = NULL;
    model->feature_max = NULL;

    model->early_stopping = 0;
    model->patience = DEFAULT_PATIENCE;
    model->min_delta = DEFAULT_MIN_DELTA;

    model->random_seed = (unsigned int)time(NULL);

    return model;
}

void free_model(LogisticRegression* model) {
    if (!model) return;
    free(model->weights);
    free(model->feature_min);
    free(model->feature_max);
    free(model);
}

int predict(const LogisticRegression* model, const double* x) {
    if (!model || !x) {
        fprintf(stderr, "Error: NULL pointer in predict\n");
        return -1;
    }
    if (!model->weights) {
        fprintf(stderr, "Error: Model not trained (weights are NULL)\n");
        return -1;
    }

    double linear_model = compute_linear_output(model, x, 1);
    double y_hat = sigmoid(linear_model);
    return (y_hat >= 0.5) ? 1 : 0;
}

int* predict_batch(const LogisticRegression* model, double** X, int n_samples) {
    if (!model || !X) {
        fprintf(stderr, "Error: NULL pointer in predict_batch\n");
        return NULL;
    }

    int* predictions = (int*)malloc(n_samples * sizeof(int));
    if (!predictions) {
        fprintf(stderr, "Error: Failed to allocate memory for predictions\n");
        return NULL;
    }

    for (int i = 0; i < n_samples; ++i) {
        predictions[i] = predict(model, X[i]);
    }
    return predictions;
}

static double compute_cost(const LogisticRegression* model, double** X, int* y,
                           int* indices, int start, int end) {
    double total_cost = 0.0;
    for (int k = start; k < end; ++k) {
        int i = indices[k];
        double linear_model = compute_linear_output(model, X[i], 0);
        double y_hat = sigmoid(linear_model);
        total_cost += -(y[i] * log(y_hat + EPSILON) + (1 - y[i]) * log(1 - y_hat + EPSILON));
    }
    return total_cost / (end - start);
}

void fit(LogisticRegression* model, double** X, int* y, int n_samples) {
    if (!model || !X || !y || n_samples <= 0) {
        fprintf(stderr, "Error: Invalid input to fit()\n");
        return;
    }

    if (model->weights) free(model->weights);
    model->weights = (double*)calloc(model->n_features, sizeof(double));
    if (!model->weights) {
        fprintf(stderr, "Error: Failed to allocate weights\n");
        return;
    }
    model->bias = 0.0;

    if (model->normalize) {
        normalize_train(model, X, n_samples);
    }

    int* indices = (int*)malloc(n_samples * sizeof(int));
    if (!indices) {
        fprintf(stderr, "Error: Failed to allocate indices\n");
        return;
    }
    for (int i = 0; i < n_samples; ++i) indices[i] = i;

    double* loss_history = (double*)malloc((model->patience + 1) * sizeof(double));
    if (!loss_history) {
        fprintf(stderr, "Error: Failed to allocate loss history\n");
        free(indices);
        return;
    }
    for (int i = 0; i <= model->patience; ++i) loss_history[i] = INFINITY;

    for (int iter = 0; iter < model->max_iter; ++iter) {
        if (model->optimizer == OPT_SGD) {
            shuffle_indices(indices, n_samples, model->random_seed + iter);
        }

        double total_cost = 0.0;
        double* dw = (double*)calloc(model->n_features, sizeof(double));
        double db = 0.0;

        if (!dw) {
            fprintf(stderr, "Error: Failed to allocate dw\n");
            free(indices);
            free(loss_history);
            return;
        }

        for (int start = 0; start < n_samples; start += model->batch_size) {
            int end = (start + model->batch_size < n_samples) ?
                      start + model->batch_size : n_samples;
            int batch_len = end - start;

            for (int k = start; k < end; ++k) {
                int i = indices[k];
                double linear_model = compute_linear_output(model, X[i], 0);
                double y_hat = sigmoid(linear_model);
                double error = y_hat - y[i];

                db += error;
                for (int j = 0; j < model->n_features; ++j) {
                    dw[j] += error * X[i][j];
                }
            }

            for (int j = 0; j < model->n_features; ++j) {
                switch (model->regularization) {
                    case REG_L1:
                        dw[j] = (dw[j] + model->lambda * sgn(model->weights[j])) / batch_len;
                        break;
                    case REG_L2:
                        dw[j] = (dw[j] + model->lambda * model->weights[j]) / batch_len;
                        break;
                    default:
                        dw[j] /= batch_len;
                        break;
                }
            }
            db /= batch_len;

            for (int j = 0; j < model->n_features; ++j) {
                model->weights[j] -= model->learning_rate * dw[j];
            }
            model->bias -= model->learning_rate * db;
        }

        free(dw);

        total_cost = compute_cost(model, X, y, indices, 0, n_samples);

        if (model->early_stopping && iter > 0) {
            for (int i = 0; i < model->patience; ++i) {
                loss_history[i] = loss_history[i + 1];
            }
            loss_history[model->patience] = total_cost;

            double improvement = fabs(loss_history[0] - loss_history[model->patience]);
            if (improvement < model->min_delta) {
                printf("Early stopping at iteration %d (improvement: %.6f < %.6f)\n",
                       iter, improvement, model->min_delta);
                break;
            }
        }

        if (iter % 100 == 0) {
            printf("Iteration: %d, Cost: %.6f\n", iter, total_cost);
        }
    }

    free(indices);
    free(loss_history);
}

void cross_validate_lr(LogisticRegression* model, double** X, int* y, int n_samples, int k_folds) {
    if (!model || !X || !y || n_samples <= 0 || k_folds <= 1) {
        fprintf(stderr, "Error: Invalid input to cross_validate_lr()\n");
        return;
    }

    FILE* log_file = fopen("log\\lr_cv_results.log", "w");
    if (!log_file) {
        fprintf(stderr, "Warning: Failed to open cross-validation log file\n");
    }

    int fold_size = n_samples / k_folds;
    int* all_indices = (int*)malloc(n_samples * sizeof(int));
    if (!all_indices) {
        fprintf(stderr, "Error: Failed to allocate indices in cross_validate_lr\n");
        if (log_file) fclose(log_file);
        return;
    }
    for (int i = 0; i < n_samples; ++i) all_indices[i] = i;
    shuffle_indices(all_indices, n_samples, model->random_seed);

    int** fold_assignments = (int**)malloc(k_folds * sizeof(int*));
    int* fold_sizes = (int*)calloc(k_folds, sizeof(int));
    if (!fold_assignments || !fold_sizes) {
        fprintf(stderr, "Error: Failed to allocate fold data in cross_validate_lr\n");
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
    if (!fold_accuracies || !fold_precisions || !fold_recalls || !fold_f1s) {
        fprintf(stderr, "Error: Failed to allocate metrics arrays\n");
        if (log_file) fclose(log_file);
        return;
    }

    for (int fold = 0; fold < k_folds; ++fold) {
        int n_train = 0, n_val = fold_sizes[fold];

        for (int f = 0; f < k_folds; ++f) {
            if (f != fold) n_train += fold_sizes[f];
        }

        double** X_train = (double**)malloc(n_train * sizeof(double*));
        int* y_train = (int*)malloc(n_train * sizeof(int));
        double** X_val = (double**)malloc(n_val * sizeof(double*));
        int* y_val = (int*)malloc(n_val * sizeof(int));

        if (!X_train || !y_train || !X_val || !y_val) {
            fprintf(stderr, "Error: Memory allocation failed in fold %d\n", fold);
            free(X_train); free(y_train); free(X_val); free(y_val);
            continue;
        }

        int train_idx = 0, val_idx = 0;
        for (int f = 0; f < k_folds; ++f) {
            for (int i = 0; i < fold_sizes[f]; ++i) {
                int sample_idx = fold_assignments[f][i];
                if (f == fold) {
                    X_val[val_idx] = X[sample_idx];
                    y_val[val_idx] = y[sample_idx];
                    val_idx++;
                } else {
                    X_train[train_idx] = X[sample_idx];
                    y_train[train_idx] = y[sample_idx];
                    train_idx++;
                }
            }
        }

        LogisticRegression* cloned = create_model(model->n_features);
        if (!cloned) {
            fprintf(stderr, "Error: Failed to create cloned model for fold %d\n", fold);
            free(X_train); free(y_train); free(X_val); free(y_val);
            continue;
        }

        cloned->learning_rate = model->learning_rate;
        cloned->max_iter = model->max_iter;
        cloned->lambda = model->lambda;
        cloned->regularization = model->regularization;
        cloned->optimizer = model->optimizer;
        cloned->batch_size = model->batch_size;
        cloned->early_stopping = model->early_stopping;
        cloned->patience = model->patience;
        cloned->min_delta = model->min_delta;
        cloned->normalize = model->normalize;
        cloned->random_seed = model->random_seed + fold + 1;

        fit(cloned, X_train, y_train, n_train);

        int* predictions = (int*)malloc(n_val * sizeof(int));
        for (int i = 0; i < n_val; ++i) {
            predictions[i] = predict(cloned, X_val[i]);
        }

        double accuracy = accuracy_score(y_val, predictions, n_val);
        double precision = precision_score(y_val, predictions, n_val);
        double recall = recall_score(y_val, predictions, n_val);
        double f1 = f1_score(y_val, predictions, n_val);

        fold_accuracies[fold] = accuracy;
        fold_precisions[fold] = precision;
        fold_recalls[fold] = recall;
        fold_f1s[fold] = f1;

        printf("Fold %d - Accuracy: %.4f, Precision: %.4f, Recall: %.4f, F1: %.4f\n",
               fold, accuracy, precision, recall, f1);
        
        if (log_file) {
            fprintf(log_file, "Fold %d - Accuracy: %.4f, Precision: %.4f, Recall: %.4f, F1: %.4f\n",
                    fold, accuracy, precision, recall, f1);
        }

        free(predictions);
        free_model(cloned);
        free(X_train);
        free(y_train);
        free(X_val);
        free(y_val);
    }

    double mean_accuracy = 0.0, mean_precision = 0.0, mean_recall = 0.0, mean_f1 = 0.0;
    for (int f = 0; f < k_folds; ++f) {
        mean_accuracy += fold_accuracies[f];
        mean_precision += fold_precisions[f];
        mean_recall += fold_recalls[f];
        mean_f1 += fold_f1s[f];
    }
    mean_accuracy /= k_folds;
    mean_precision /= k_folds;
    mean_recall /= k_folds;
    mean_f1 /= k_folds;

    double std_accuracy = 0.0, std_precision = 0.0, std_recall = 0.0, std_f1 = 0.0;
    for (int f = 0; f < k_folds; ++f) {
        std_accuracy += pow(fold_accuracies[f] - mean_accuracy, 2);
        std_precision += pow(fold_precisions[f] - mean_precision, 2);
        std_recall += pow(fold_recalls[f] - mean_recall, 2);
        std_f1 += pow(fold_f1s[f] - mean_f1, 2);
    }
    std_accuracy = sqrt(std_accuracy / k_folds);
    std_precision = sqrt(std_precision / k_folds);
    std_recall = sqrt(std_recall / k_folds);
    std_f1 = sqrt(std_f1 / k_folds);

    printf("\n=== Logistic Regression Cross-Validation Summary ===\n");
    printf("Mean Accuracy: %.4f (+/- %.4f)\n", mean_accuracy, std_accuracy);
    printf("Mean Precision: %.4f (+/- %.4f)\n", mean_precision, std_precision);
    printf("Mean Recall: %.4f (+/- %.4f)\n", mean_recall, std_recall);
    printf("Mean F1 Score: %.4f (+/- %.4f)\n", mean_f1, std_f1);

    if (log_file) {
        fprintf(log_file, "\n=== Logistic Regression Cross-Validation Summary ===\n");
        fprintf(log_file, "Mean Accuracy: %.4f (+/- %.4f)\n", mean_accuracy, std_accuracy);
        fprintf(log_file, "Mean Precision: %.4f (+/- %.4f)\n", mean_precision, std_precision);
        fprintf(log_file, "Mean Recall: %.4f (+/- %.4f)\n", mean_recall, std_recall);
        fprintf(log_file, "Mean F1 Score: %.4f (+/- %.4f)\n", mean_f1, std_f1);
        fclose(log_file);
        printf("Cross-validation results saved to lr_cv_results.log\n");
    }

    free(fold_accuracies);
    free(fold_precisions);
    free(fold_recalls);
    free(fold_f1s);

    for (int f = 0; f < k_folds; ++f) {
        free(fold_assignments[f]);
    }
    free(fold_assignments);
    free(fold_sizes);
    free(fold_counters);
    free(all_indices);
}

void save_model(const LogisticRegression* model, const char* filename) {
    if (!model || !filename) {
        fprintf(stderr, "Error: NULL pointer in save_model\n");
        return;
    }

    FILE* fp = fopen(filename, "wb");
    if (!fp) {
        perror("Error: Failed to open file for writing");
        return;
    }

    if (fwrite(&model->n_features, sizeof(int), 1, fp) != 1) {
        perror("Error: Failed to write n_features");
        fclose(fp);
        return;
    }

    if (fwrite(model->weights, sizeof(double), model->n_features, fp) != (size_t)model->n_features) {
        perror("Error: Failed to write weights");
        fclose(fp);
        return;
    }

    if (fwrite(&model->bias, sizeof(double), 1, fp) != 1) {
        perror("Error: Failed to write bias");
        fclose(fp);
        return;
    }

    if (fwrite(&model->normalize, sizeof(int), 1, fp) != 1) {
        perror("Error: Failed to write normalize flag");
        fclose(fp);
        return;
    }

    if (model->normalize) {
        if (fwrite(model->feature_min, sizeof(double), model->n_features, fp) != (size_t)model->n_features ||
            fwrite(model->feature_max, sizeof(double), model->n_features, fp) != (size_t)model->n_features) {
            perror("Error: Failed to write normalization parameters");
            fclose(fp);
            return;
        }
    }

    fclose(fp);
    printf("Model saved to %s\n", filename);
}

LogisticRegression* load_model(const char* filename) {
    if (!filename) {
        fprintf(stderr, "Error: NULL filename in load_model\n");
        return NULL;
    }

    FILE* fp = fopen(filename, "rb");
    if (!fp) {
        perror("Error: Failed to open model file");
        return NULL;
    }

    LogisticRegression* model = (LogisticRegression*)malloc(sizeof(LogisticRegression));
    if (!model) {
        fprintf(stderr, "Error: Failed to allocate model\n");
        fclose(fp);
        return NULL;
    }

    if (fread(&model->n_features, sizeof(int), 1, fp) != 1) {
        fprintf(stderr, "Error: Failed to read n_features\n");
        free(model);
        fclose(fp);
        return NULL;
    }

    model->weights = (double*)malloc(model->n_features * sizeof(double));
    if (!model->weights || fread(model->weights, sizeof(double), model->n_features, fp) != (size_t)model->n_features) {
        fprintf(stderr, "Error: Failed to read weights\n");
        free(model->weights);
        free(model);
        fclose(fp);
        return NULL;
    }

    if (fread(&model->bias, sizeof(double), 1, fp) != 1) {
        fprintf(stderr, "Error: Failed to read bias\n");
        free(model->weights);
        free(model);
        fclose(fp);
        return NULL;
    }

    if (fread(&model->normalize, sizeof(int), 1, fp) != 1) {
        fprintf(stderr, "Error: Failed to read normalize flag\n");
        free(model->weights);
        free(model);
        fclose(fp);
        return NULL;
    }

    if (model->normalize) {
        model->feature_min = (double*)malloc(model->n_features * sizeof(double));
        model->feature_max = (double*)malloc(model->n_features * sizeof(double));
        if (!model->feature_min || !model->feature_max ||
            fread(model->feature_min, sizeof(double), model->n_features, fp) != (size_t)model->n_features ||
            fread(model->feature_max, sizeof(double), model->n_features, fp) != (size_t)model->n_features) {
            fprintf(stderr, "Error: Failed to read normalization parameters\n");
            free(model->feature_min);
            free(model->feature_max);
            free(model->weights);
            free(model);
            fclose(fp);
            return NULL;
        }
    } else {
        model->feature_min = NULL;
        model->feature_max = NULL;
    }

    model->learning_rate = DEFAULT_LEARNING_RATE;
    model->max_iter = DEFAULT_MAX_ITER;
    model->lambda = DEFAULT_LAMBDA;
    model->regularization = REG_L2;
    model->optimizer = OPT_MINIBATCH;
    model->batch_size = DEFAULT_BATCH_SIZE;
    model->early_stopping = 0;
    model->patience = DEFAULT_PATIENCE;
    model->min_delta = DEFAULT_MIN_DELTA;
    model->random_seed = (unsigned int)time(NULL);

    fclose(fp);
    printf("Model loaded from %s\n", filename);
    return model;
}