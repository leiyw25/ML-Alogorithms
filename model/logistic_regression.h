#ifndef LOGISTIC_REGRESSION_H
#define LOGISTIC_REGRESSION_H

#include <stdio.h>

#define DEFAULT_LEARNING_RATE 0.01
#define DEFAULT_MAX_ITER 1000
#define DEFAULT_LAMBDA 0.01
#define DEFAULT_BATCH_SIZE 32
#define DEFAULT_PATIENCE 5
#define DEFAULT_MIN_DELTA 1e-4
#define EPSILON 1e-8
#define NORMALIZATION_RANGE_MIN 1e-8

typedef enum {
    REG_NONE,
    REG_L1,
    REG_L2
} Regularization;

typedef enum {
    OPT_BGD,
    OPT_SGD,
    OPT_MINIBATCH
} Optimizer;

typedef struct {
    double *weights;
    double bias;
    int n_features;

    double learning_rate;
    int max_iter;
    double lambda;
    Regularization regularization;
    Optimizer optimizer;
    int batch_size;

    int normalize;
    double *feature_min;
    double *feature_max;

    int early_stopping;
    int patience;
    double min_delta;

    unsigned int random_seed;
} LogisticRegression;

/**
 * Creates a new logistic regression model with the specified number of features.
 * @param n_features Number of input features
 * @return Pointer to newly allocated LogisticRegression model, or NULL on failure
 */
LogisticRegression* create_model(int n_features);

/**
 * Frees all memory allocated for the logistic regression model.
 * @param model Pointer to LogisticRegression model to free
 */
void free_model(LogisticRegression* model);

/**
 * Predicts the class label for a single sample using the trained model.
 * @param model Pointer to trained LogisticRegression model
 * @param x Pointer to feature array of size n_features
 * @return Predicted class label (0 or 1), or -1 on error
 */
int predict(const LogisticRegression* model, const double* x);

/**
 * Predicts class labels for multiple samples.
 * @param model Pointer to trained LogisticRegression model
 * @param X Pointer to 2D array of features [n_samples][n_features]
 * @param n_samples Number of samples to predict
 * @return Pointer to array of predicted labels, or NULL on error
 */
int* predict_batch(const LogisticRegression* model, double** X, int n_samples);

/**
 * Trains the logistic regression model using gradient descent.
 * @param model Pointer to LogisticRegression model
 * @param X Pointer to 2D array of training features [n_samples][n_features]
 * @param y Array of training labels (0 or 1)
 * @param n_samples Number of training samples
 */
void fit(LogisticRegression* model, double** X, int* y, int n_samples);

/**
 * Performs k-fold cross-validation to evaluate model performance.
 * @param model Pointer to LogisticRegression model (parameters will be copied)
 * @param X Pointer to 2D array of features [n_samples][n_features]
 * @param y Array of labels
 * @param n_samples Number of samples
 * @param k_folds Number of folds for cross-validation
 */
void cross_validate_lr(LogisticRegression* model, double** X, int* y, int n_samples, int k_folds);

/**
 * Saves the trained model to a binary file.
 * @param model Pointer to trained LogisticRegression model
 * @param filename Path to output file
 */
void save_model(const LogisticRegression* model, const char* filename);

/**
 * Loads a logistic regression model from a binary file.
 * @param filename Path to model file
 * @return Pointer to loaded LogisticRegression model, or NULL on failure
 */
LogisticRegression* load_model(const char* filename);

#endif