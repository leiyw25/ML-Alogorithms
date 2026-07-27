#include "svm.h"
#include "data_utils.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>

static void shuffle_indices(int* indices, int n, unsigned int seed) {
    srand(seed);
    for (int i = n - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        int temp = indices[i];
        indices[i] = indices[j];
        indices[j] = temp;
    }
}

static double compute_margin(double label, double* w, double* x, double b, int n_features) {
    return label * (dot_product(w, x, n_features) + b);
}

static double compute_svm_cost(double* w, int n_features, double C,
                               double** X, double* y_svm, int* indices,
                               int n_samples, int n_full) {
    double reg_term = 0.0;
    double loss_term = 0.0;

    for (int j = 0; j < n_features; ++j) {
        reg_term += w[j] * w[j];
    }
    reg_term *= 0.5;

    for (int i = 0; i < n_full; ++i) {
        int idx = indices ? indices[i] : i;
        double margin = y_svm[idx] * (dot_product(w, X[idx], n_features) + 0.0);
        if (margin < MARGIN_THRESHOLD) {
            loss_term += MARGIN_THRESHOLD - margin;
        }
    }

    return reg_term + C * loss_term;
}

SVM* create_svm(int n_features) {
    if (n_features <= 0) {
        fprintf(stderr, "Error: n_features must be positive\n");
        return NULL;
    }

    SVM* model = (SVM*)malloc(sizeof(SVM));
    if (!model) {
        fprintf(stderr, "Error: Failed to allocate memory for SVM model\n");
        return NULL;
    }

    model->n_features = n_features;
    model->w = (double*)calloc(n_features, sizeof(double));
    if (!model->w) {
        fprintf(stderr, "Error: Failed to allocate memory for weight vector\n");
        free(model);
        return NULL;
    }

    model->b = 0.0;
    model->C = DEFAULT_C;
    model->tol = DEFAULT_TOL;
    model->learning_rate = DEFAULT_LEARNING_RATE;
    model->max_iter = DEFAULT_MAX_ITER;
    model->verbose = false;
    model->early_stopping = 0;
    model->patience = DEFAULT_PATIENCE;
    model->min_delta = DEFAULT_MIN_DELTA;
    model->random_seed = (unsigned int)time(NULL);

    return model;
}

void free_svm(SVM* model) {
    if (!model) return;
    free(model->w);
    free(model);
}

void set_svm_params(SVM* model, double C, double tol, int max_iter, bool verbose) {
    if (!model) return;

    model->C = C;
    model->tol = tol;
    model->max_iter = max_iter;
    model->verbose = verbose;
}

double dot_product(double* a, double* b, int n) {
    if (!a || !b || n <= 0) {
        fprintf(stderr, "Error: Invalid input to dot_product\n");
        return 0.0;
    }

    double result = 0.0;
    for (int i = 0; i < n; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

void fit_svm(SVM* model, double** X, int* y, int n_samples) {
    if (!model || !X || !y || n_samples <= 0) {
        fprintf(stderr, "Error: Invalid input to fit_svm\n");
        return;
    }

    if (!model->w) {
        fprintf(stderr, "Error: Model weight vector is NULL, call create_svm first\n");
        return;
    }

    int n_features = model->n_features;

    double* y_svm = (double*)malloc(n_samples * sizeof(double));
    if (!y_svm) {
        fprintf(stderr, "Error: Failed to allocate memory for label conversion\n");
        return;
    }
    for (int i = 0; i < n_samples; ++i) {
        y_svm[i] = (y[i] == 1) ? 1.0 : -1.0;
    }

    for (int i = 0; i < n_features; ++i) {
        model->w[i] = 0.0;
    }
    model->b = 0.0;

    int* indices = (int*)malloc(n_samples * sizeof(int));
    if (!indices) {
        fprintf(stderr, "Error: Failed to allocate indices array\n");
        free(y_svm);
        return;
    }
    for (int i = 0; i < n_samples; ++i) indices[i] = i;

    double* loss_history = (double*)malloc((model->patience + 1) * sizeof(double));
    if (!loss_history) {
        fprintf(stderr, "Error: Failed to allocate loss history\n");
        free(indices);
        free(y_svm);
        return;
    }
    for (int i = 0; i <= model->patience; ++i) loss_history[i] = INFINITY;

    for (int iter = 0; iter < model->max_iter; ++iter) {
        shuffle_indices(indices, n_samples, model->random_seed + iter);

        double* dw = (double*)calloc(n_features, sizeof(double));
        double db = 0.0;

        if (!dw) {
            fprintf(stderr, "Error: Failed to allocate dw array\n");
            free(indices);
            free(loss_history);
            free(y_svm);
            return;
        }

        for (int i = 0; i < n_samples; ++i) {
            int sample_idx = indices[i];
            double margin = y_svm[sample_idx] * (dot_product(model->w, X[sample_idx], n_features) + model->b);

            if (margin < MARGIN_THRESHOLD) {
                for (int j = 0; j < n_features; ++j) {
                    dw[j] += -y_svm[sample_idx] * X[sample_idx][j];
                }
                db += -y_svm[sample_idx];
            }
        }

        double reg_term = 0.0;
        for (int j = 0; j < n_features; ++j) {
            reg_term += model->w[j] * model->w[j];
            dw[j] = model->w[j] + model->C * dw[j];
        }
        reg_term *= 0.5;

        double learning_rate = model->learning_rate / n_samples;
        for (int j = 0; j < n_features; ++j) {
            model->w[j] -= learning_rate * dw[j];
        }
        model->b -= learning_rate * db;

        free(dw);

        double cost = compute_svm_cost(model->w, n_features, model->C,
                                        X, y_svm, NULL, 0, n_samples);

        if (model->early_stopping && iter > 0) {
            for (int i = 0; i < model->patience; ++i) {
                loss_history[i] = loss_history[i + 1];
            }
            loss_history[model->patience] = cost;

            double improvement = fabs(loss_history[0] - loss_history[model->patience]);
            if (improvement < model->min_delta) {
                if (model->verbose) {
                    printf("Early stopping at iteration %d (improvement: %.6f < %.6f)\n",
                           iter, improvement, model->min_delta);
                }
                break;
            }
        }

        if (model->verbose && (iter % 100 == 0 || iter == model->max_iter - 1)) {
            printf("Iteration %d: Cost=%.6f\n", iter, cost);
        }
    }

    free(indices);
    free(loss_history);
    free(y_svm);
}

int predict_svm(SVM* model, double* x) {
    if (!model || !x) {
        fprintf(stderr, "Error: NULL pointer in predict_svm\n");
        return -1;
    }

    if (!model->w) {
        fprintf(stderr, "Error: Model not trained (weights are NULL)\n");
        return -1;
    }

    double decision = model->b;
    for (int i = 0; i < model->n_features; ++i) {
        decision += model->w[i] * x[i];
    }

    return (decision >= 0) ? 1 : 0;
}

int* predict_batch_svm(SVM* model, double** X, int n_samples) {
    if (!model || !X || n_samples <= 0) {
        fprintf(stderr, "Error: Invalid input to predict_batch_svm\n");
        return NULL;
    }

    int* predictions = (int*)malloc(n_samples * sizeof(int));
    if (!predictions) {
        fprintf(stderr, "Error: Failed to allocate memory for predictions\n");
        return NULL;
    }

    for (int i = 0; i < n_samples; ++i) {
        predictions[i] = predict_svm(model, X[i]);
    }

    return predictions;
}

void cross_validate_svm(SVM* model, double** X, int* y, int n_samples, int k_folds) {
    if (!model || !X || !y || n_samples <= 0 || k_folds <= 1) {
        fprintf(stderr, "Error: Invalid input to cross_validate_svm\n");
        return;
    }

    FILE* log_file = fopen("log\\svm_cv_results.log", "w");
    if (!log_file) {
        fprintf(stderr, "Warning: Failed to open cross-validation log file\n");
    }

    int fold_size = n_samples / k_folds;
    int* all_indices = (int*)malloc(n_samples * sizeof(int));
    if (!all_indices) {
        fprintf(stderr, "Error: Failed to allocate indices in cross_validate_svm\n");
        if (log_file) fclose(log_file);
        return;
    }
    for (int i = 0; i < n_samples; ++i) all_indices[i] = i;
    shuffle_indices(all_indices, n_samples, model->random_seed);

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
    if (!fold_accuracies || !fold_precisions || !fold_recalls || !fold_f1s) {
        fprintf(stderr, "Error: Failed to allocate metrics arrays\n");
        if (log_file) fclose(log_file);
        return;
    }

    int total_correct = 0;
    int total_samples = 0;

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

        SVM* cloned = create_svm(model->n_features);
        if (!cloned) {
            fprintf(stderr, "Error: Failed to create cloned model for fold %d\n", fold);
            free(X_train); free(y_train); free(X_val); free(y_val);
            continue;
        }

        cloned->C = model->C;
        cloned->tol = model->tol;
        cloned->learning_rate = model->learning_rate;
        cloned->max_iter = model->max_iter;
        cloned->verbose = model->verbose;
        cloned->early_stopping = model->early_stopping;
        cloned->patience = model->patience;
        cloned->min_delta = model->min_delta;
        cloned->random_seed = model->random_seed + fold + 1;

        fit_svm(cloned, X_train, y_train, n_train);

        int* predictions = (int*)malloc(n_val * sizeof(int));
        for (int i = 0; i < n_val; ++i) {
            predictions[i] = predict_svm(cloned, X_val[i]);
        }

        double accuracy = accuracy_score(y_val, predictions, n_val);
        double precision = precision_score(y_val, predictions, n_val);
        double recall = recall_score(y_val, predictions, n_val);
        double f1 = f1_score(y_val, predictions, n_val);

        fold_accuracies[fold] = accuracy;
        fold_precisions[fold] = precision;
        fold_recalls[fold] = recall;
        fold_f1s[fold] = f1;

        int tp = 0, tn = 0, fp = 0, fn = 0;
        for (int i = 0; i < n_val; ++i) {
            int pred = predictions[i];
            if (pred == y_val[i]) {
                if (pred == 1) tp++;
                else tn++;
            } else {
                if (pred == 1) fp++;
                else fn++;
            }
        }

        total_correct += tp + tn;
        total_samples += n_val;

        printf("Fold %d - Accuracy: %.4f, Precision: %.4f, Recall: %.4f, F1: %.4f (TP:%d TN:%d FP:%d FN:%d)\n",
               fold, accuracy, precision, recall, f1, tp, tn, fp, fn);

        if (log_file) {
            fprintf(log_file, "Fold %d - Accuracy: %.4f, Precision: %.4f, Recall: %.4f, F1: %.4f (TP:%d TN:%d FP:%d FN:%d)\n",
                    fold, accuracy, precision, recall, f1, tp, tn, fp, fn);
        }

        free(predictions);
        free_svm(cloned);
        free(X_train);
        free(y_train);
        free(X_val);
        free(y_val);
    }

    for (int f = 0; f < k_folds; ++f) {
        free(fold_assignments[f]);
    }
    free(fold_assignments);
    free(fold_sizes);
    free(fold_counters);
    free(all_indices);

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

    printf("\n=== Support Vector Machine Cross-Validation Summary ===\n");
    printf("Mean Accuracy: %.4f (+/- %.4f)\n", mean_accuracy, std_accuracy);
    printf("Mean Precision: %.4f (+/- %.4f)\n", mean_precision, std_precision);
    printf("Mean Recall: %.4f (+/- %.4f)\n", mean_recall, std_recall);
    printf("Mean F1 Score: %.4f (+/- %.4f)\n", mean_f1, std_f1);
    printf("Total Samples: %d, Correct: %d\n", total_samples, total_correct);

    if (log_file) {
        fprintf(log_file, "\n=== Support Vector Machine Cross-Validation Summary ===\n");
        fprintf(log_file, "Mean Accuracy: %.4f (+/- %.4f)\n", mean_accuracy, std_accuracy);
        fprintf(log_file, "Mean Precision: %.4f (+/- %.4f)\n", mean_precision, std_precision);
        fprintf(log_file, "Mean Recall: %.4f (+/- %.4f)\n", mean_recall, std_recall);
        fprintf(log_file, "Mean F1 Score: %.4f (+/- %.4f)\n", mean_f1, std_f1);
        fprintf(log_file, "Total Samples: %d, Correct: %d\n", total_samples, total_correct);
        fclose(log_file);
        printf("Cross-validation results saved to svm_cv_results.log\n");
    }

    free(fold_accuracies);
    free(fold_precisions);
    free(fold_recalls);
    free(fold_f1s);
}

void save_svm(const SVM* model, const char* filename) {
    if (!model || !filename) {
        fprintf(stderr, "Error: NULL pointer in save_svm\n");
        return;
    }

    FILE* fp = fopen(filename, "wb");
    if (!fp) {
        perror("Error: Failed to open file for writing");
        return;
    }

    int magic = 0x53464D53; // "SFMS"
    fwrite(&magic, sizeof(int), 1, fp);

    fwrite(&model->n_features, sizeof(int), 1, fp);

    if (fwrite(model->w, sizeof(double), model->n_features, fp) != (size_t)model->n_features) {
        perror("Error: Failed to write weights");
        fclose(fp);
        return;
    }

    fwrite(&model->b, sizeof(double), 1, fp);
    fwrite(&model->C, sizeof(double), 1, fp);
    fwrite(&model->tol, sizeof(double), 1, fp);
    fwrite(&model->learning_rate, sizeof(double), 1, fp);
    fwrite(&model->max_iter, sizeof(int), 1, fp);
    fwrite(&model->verbose, sizeof(bool), 1, fp);
    fwrite(&model->early_stopping, sizeof(int), 1, fp);
    fwrite(&model->patience, sizeof(int), 1, fp);
    fwrite(&model->min_delta, sizeof(double), 1, fp);
    fwrite(&model->random_seed, sizeof(unsigned int), 1, fp);

    fclose(fp);
    printf("SVM model saved to %s\n", filename);
}

SVM* load_svm(const char* filename) {
    if (!filename) {
        fprintf(stderr, "Error: NULL filename in load_svm\n");
        return NULL;
    }

    FILE* fp = fopen(filename, "rb");
    if (!fp) {
        perror("Error: Failed to open model file");
        return NULL;
    }

    int magic;
    if (fread(&magic, sizeof(int), 1, fp) != 1 || magic != 0x53464D53) {
        fprintf(stderr, "Error: Invalid file format in %s\n", filename);
        fclose(fp);
        return NULL;
    }

    int n_features;
    if (fread(&n_features, sizeof(int), 1, fp) != 1) {
        fprintf(stderr, "Error: Failed to read n_features\n");
        fclose(fp);
        return NULL;
    }

    SVM* model = create_svm(n_features);
    if (!model) {
        fclose(fp);
        return NULL;
    }

    if (fread(model->w, sizeof(double), n_features, fp) != (size_t)n_features) {
        fprintf(stderr, "Error: Failed to read weights\n");
        free_svm(model);
        fclose(fp);
        return NULL;
    }

    if (fread(&model->b, sizeof(double), 1, fp) != 1 ||
        fread(&model->C, sizeof(double), 1, fp) != 1 ||
        fread(&model->tol, sizeof(double), 1, fp) != 1 ||
        fread(&model->learning_rate, sizeof(double), 1, fp) != 1 ||
        fread(&model->max_iter, sizeof(int), 1, fp) != 1 ||
        fread(&model->verbose, sizeof(bool), 1, fp) != 1 ||
        fread(&model->early_stopping, sizeof(int), 1, fp) != 1 ||
        fread(&model->patience, sizeof(int), 1, fp) != 1 ||
        fread(&model->min_delta, sizeof(double), 1, fp) != 1 ||
        fread(&model->random_seed, sizeof(unsigned int), 1, fp) != 1) {
        fprintf(stderr, "Error: Failed to read model parameters\n");
        free_svm(model);
        fclose(fp);
        return NULL;
    }

    fclose(fp);
    printf("SVM model loaded from %s\n", filename);
    return model;
}