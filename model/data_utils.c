#include "data_utils.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdio.h>
#include <math.h>

double sgn(double x) {
    return (x > 0) - (x < 0);
}

double sigmoid(double z) {
    if (z > 20.0) return 0.999999;
    if (z < -20.0) return 0.000001;
    return 1.0 / (1.0 + exp(-z));
}

double mean_squared_error(double* targets, double* predictions, int n_samples) {
    if (!targets || !predictions || n_samples <= 0) {
        return 0.0;
    }

    double sum = 0.0;
    for (int i = 0; i < n_samples; i++) {
        double diff = targets[i] - predictions[i];
        sum += diff * diff;
    }
    return sum / n_samples;
}

void shuffle_pointers(double*** X, int** y, int n) {
    if (!X || !y || n <= 1) {
        return;
    }

    for (int i = n - 1; i > 0; --i) {
        int j = rand() % (i + 1);

        double* temp_X = (*X)[i];
        (*X)[i] = (*X)[j];
        (*X)[j] = temp_X;

        int temp_y = (*y)[i];
        (*y)[i] = (*y)[j];
        (*y)[j] = temp_y;
    }
}

void train_test_split(double** X, int* y, int n_samples, double test_size,
                      double*** X_train, double*** X_test,
                      int** y_train, int** y_test, int* n_train, int* n_test) {
    if (!X || !y || n_samples <= 0 || test_size <= 0.0 || test_size >= 1.0) {
        fprintf(stderr, "Error: Invalid parameters in train_test_split\n");
        return;
    }

    srand((unsigned int)time(NULL));

    int n_pos = 0, n_neg = 0;
    for (int i = 0; i < n_samples; ++i) {
        if (y[i] == 1) {
            ++n_pos;
        } else {
            ++n_neg;
        }
    }

    printf("[+] Positive samples: %d\n", n_pos);
    printf("[+] Negative samples: %d\n", n_neg);

    int* indices_pos = (int*)malloc(n_pos * sizeof(int));
    int* indices_neg = (int*)malloc(n_neg * sizeof(int));
    if (!indices_pos || !indices_neg) {
        fprintf(stderr, "Error: Failed to allocate memory for indices\n");
        free(indices_pos);
        free(indices_neg);
        return;
    }

    int pos_idx = 0, neg_idx = 0;
    for (int i = 0; i < n_samples; ++i) {
        if (y[i] == 1) {
            indices_pos[pos_idx++] = i;
        } else {
            indices_neg[neg_idx++] = i;
        }
    }

    for (int i = n_pos - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        int tmp = indices_pos[i];
        indices_pos[i] = indices_pos[j];
        indices_pos[j] = tmp;
    }

    for (int i = n_neg - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        int tmp = indices_neg[i];
        indices_neg[i] = indices_neg[j];
        indices_neg[j] = tmp;
    }

    int test_pos = (int)(n_pos * test_size);
    int test_neg = (int)(n_neg * test_size);
    int train_pos = n_pos - test_pos;
    int train_neg = n_neg - test_neg;

    *n_test = test_pos + test_neg;
    *n_train = train_pos + train_neg;

    printf("[+] Test set size: %d\n", *n_test);
    printf("[+] Training set size: %d\n", *n_train);

    *X_train = (double**)malloc(*n_train * sizeof(double*));
    *X_test = (double**)malloc(*n_test * sizeof(double*));
    *y_train = (int*)malloc(*n_train * sizeof(int));
    *y_test = (int*)malloc(*n_test * sizeof(int));

    if (!*X_train || !*X_test || !*y_train || !*y_test) {
        fprintf(stderr, "Error: Failed to allocate memory for train/test splits\n");
        free(indices_pos);
        free(indices_neg);
        free(*X_train);
        free(*X_test);
        free(*y_train);
        free(*y_test);
        *X_train = NULL;
        *X_test = NULL;
        *y_train = NULL;
        *y_test = NULL;
        return;
    }

    int t = 0, v = 0;

    for (int i = 0; i < train_pos; ++i) {
        (*X_train)[t] = X[indices_pos[i]];
        (*y_train)[t++] = y[indices_pos[i]];
    }

    for (int i = 0; i < train_neg; ++i) {
        (*X_train)[t] = X[indices_neg[i]];
        (*y_train)[t++] = y[indices_neg[i]];
    }

    for (int i = train_pos; i < n_pos; ++i) {
        (*X_test)[v] = X[indices_pos[i]];
        (*y_test)[v++] = y[indices_pos[i]];
    }

    for (int i = train_neg; i < n_neg; ++i) {
        (*X_test)[v] = X[indices_neg[i]];
        (*y_test)[v++] = y[indices_neg[i]];
    }

    shuffle_pointers(X_train, y_train, *n_train);
    shuffle_pointers(X_test, y_test, *n_test);

    free(indices_pos);
    free(indices_neg);
}

ssize_t my_getline(char** lineptr, size_t* n, FILE* stream) {
    if (!lineptr || !n || !stream) {
        return -1;
    }

    size_t pos = 0;
    if (*lineptr == NULL) {
        *lineptr = malloc(128);
        if (*lineptr == NULL) {
            return -1;
        }
        *n = 128;
    }

    int c;
    while ((c = fgetc(stream)) != EOF) {
        if (pos + 1 >= *n) {
            size_t new_size = *n * 2;
            char* new_ptr = realloc(*lineptr, new_size);
            if (new_ptr == NULL) {
                return -1;
            }
            *lineptr = new_ptr;
            *n = new_size;
        }

        (*lineptr)[pos++] = c;
        if (c == '\n') {
            break;
        }
    }

    if (pos == 0 && c == EOF) {
        return -1;
    }

    (*lineptr)[pos] = '\0';
    return (ssize_t)pos;
}

int read_csv(const char* filename, double*** X, int** y, int* n_samples, int* n_features) {
    if (!filename || !X || !y || !n_samples || !n_features) {
        fprintf(stderr, "Error: Invalid parameters in read_csv\n");
        return -1;
    }

    FILE* fp = fopen(filename, "r");
    if (!fp) {
        perror("Error: Failed to open CSV file");
        return -1;
    }

    char* line = NULL;
    size_t len = 0;
    int capacity = 10;
    *n_samples = 0;

    if (my_getline(&line, &len, fp) == -1) {
        fprintf(stderr, "Error: CSV file is empty\n");
        free(line);
        fclose(fp);
        return -1;
    }

    char* token = strtok(line, ",");
    int temp_count = 0;
    while (token != NULL) {
        temp_count++;
        token = strtok(NULL, ",");
    }
    *n_features = temp_count - 1;

    rewind(fp);

    *X = (double**)malloc(capacity * sizeof(double*));
    *y = (int*)malloc(capacity * sizeof(int));
    if (!*X || !*y) {
        fprintf(stderr, "Error: Failed to allocate memory for data\n");
        free(line);
        fclose(fp);
        free(*X);
        free(*y);
        return -1;
    }

    int i = 0;
    while (my_getline(&line, &len, fp) != -1) {
        if (i >= capacity) {
            capacity *= 2;
            double** new_X = (double**)realloc(*X, capacity * sizeof(double*));
            int* new_y = (int*)realloc(*y, capacity * sizeof(int));
            if (!new_X || !new_y) {
                fprintf(stderr, "Error: Failed to reallocate memory\n");
                free(new_X);
                free(new_y);
                free(line);
                fclose(fp);
                *n_samples = i;
                return -1;
            }
            *X = new_X;
            *y = new_y;
        }

        char* saveptr;
        token = strtok_r(line, ",", &saveptr);
        double* features = (double*)malloc((*n_features) * sizeof(double));
        if (!features) {
            fprintf(stderr, "Error: Failed to allocate memory for features\n");
            continue;
        }

        int j;
        for (j = 0; j < *n_features; ++j) {
            if (token == NULL) break;
            features[j] = atof(token);
            token = strtok_r(NULL, ",", &saveptr);
        }

        if (token == NULL || j < *n_features) {
            fprintf(stderr, "Warning: Incomplete data at line %d\n", i + 1);
            free(features);
            continue;
        }

        (*X)[i] = features;
        (*y)[i] = atoi(token);
        i++;
    }

    free(line);
    fclose(fp);
    *n_samples = i;

    double** final_X = (double**)realloc(*X, (*n_samples) * sizeof(double*));
    int* final_y = (int*)realloc(*y, (*n_samples) * sizeof(int));
    if (final_X && final_y) {
        *X = final_X;
        *y = final_y;
    }

    return 0;
}

void normalize_features(double** X, int n_samples, int n_features) {
    if (!X || n_samples <= 0 || n_features <= 0) {
        return;
    }

    for (int j = 0; j < n_features; ++j) {
        double sum = 0.0;
        for (int i = 0; i < n_samples; ++i) {
            sum += X[i][j];
        }
        double mean = sum / n_samples;

        double std = 0.0;
        for (int i = 0; i < n_samples; ++i) {
            std += (X[i][j] - mean) * (X[i][j] - mean);
        }
        std = sqrt(std / n_samples);

        if (std < 1e-10) {
            continue;
        }

        for (int i = 0; i < n_samples; ++i) {
            X[i][j] = (X[i][j] - mean) / std;
        }
    }
}

double accuracy_score(int* y_true, int* y_pred, int n_samples) {
    if (!y_true || !y_pred || n_samples <= 0) {
        return 0.0;
    }

    int correct = 0;
    for (int i = 0; i < n_samples; ++i) {
        if (y_true[i] == y_pred[i]) {
            correct++;
        }
    }
    return (double)correct / n_samples;
}

double precision_score(int* y_true, int* y_pred, int n_samples) {
    if (!y_true || !y_pred || n_samples <= 0) {
        return 0.0;
    }

    int tp = 0, fp = 0;
    for (int i = 0; i < n_samples; ++i) {
        if (y_pred[i] == 1 && y_true[i] == 1) tp++;
        if (y_pred[i] == 1 && y_true[i] == 0) fp++;
    }
    return (tp + fp) == 0 ? 0.0 : (double)tp / (tp + fp);
}

double recall_score(int* y_true, int* y_pred, int n_samples) {
    if (!y_true || !y_pred || n_samples <= 0) {
        return 0.0;
    }

    int tp = 0, fn = 0;
    for (int i = 0; i < n_samples; ++i) {
        if (y_pred[i] == 1 && y_true[i] == 1) tp++;
        if (y_pred[i] == 0 && y_true[i] == 1) fn++;
    }
    return (tp + fn) == 0 ? 0.0 : (double)tp / (tp + fn);
}

double f1_score(int* y_true, int* y_pred, int n_samples) {
    double p = precision_score(y_true, y_pred, n_samples);
    double r = recall_score(y_true, y_pred, n_samples);
    return (p + r) == 0 ? 0.0 : 2.0 * p * r / (p + r);
}