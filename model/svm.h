#ifndef SVM_H
#define SVM_H

#include <stdbool.h>

#define DEFAULT_C 1.0
#define DEFAULT_TOL 1e-3
#define DEFAULT_MAX_ITER 1000
#define DEFAULT_LEARNING_RATE 0.01
#define DEFAULT_PATIENCE 5
#define DEFAULT_MIN_DELTA 1e-4
#define EPSILON 1e-8
#define MARGIN_THRESHOLD 1.0

typedef struct {
    int n_features;
    double* w;
    double b;
    double C;
    double tol;
    double learning_rate;
    int max_iter;
    bool verbose;
    int early_stopping;
    int patience;
    double min_delta;
    unsigned int random_seed;
} SVM;

/**
 * Creates a new SVM model with the specified number of features.
 * @param n_features Number of input features
 * @return Pointer to newly allocated SVM model, or NULL on failure
 */
SVM* create_svm(int n_features);

/**
 * Frees all memory allocated for the SVM model.
 * @param model Pointer to SVM model to free
 */
void free_svm(SVM* model);

/**
 * Sets SVM model training parameters.
 * @param model Pointer to SVM model
 * @param C Regularization parameter
 * @param tol Tolerance for stopping criterion
 * @param max_iter Maximum number of iterations
 * @param verbose Enable verbose output
 */
void set_svm_params(SVM* model, double C, double tol, int max_iter, bool verbose);

/**
 * Computes the dot product of two vectors.
 * @param a Pointer to first vector
 * @param b Pointer to second vector
 * @param n Vector dimension
 * @return Dot product result
 */
double dot_product(double* a, double* b, int n);

/**
 * Trains the SVM model using gradient descent.
 * @param model Pointer to SVM model
 * @param X Pointer to 2D array of training features [n_samples][n_features]
 * @param y Array of training labels (0 or 1)
 * @param n_samples Number of training samples
 */
void fit_svm(SVM* model, double** X, int* y, int n_samples);

/**
 * Predicts the class label for a single sample.
 * @param model Pointer to trained SVM model
 * @param x Pointer to feature array of size n_features
 * @return Predicted class label (0 or 1), or -1 on error
 */
int predict_svm(SVM* model, double* x);

/**
 * Predicts class labels for multiple samples.
 * @param model Pointer to trained SVM model
 * @param X Pointer to 2D array of features [n_samples][n_features]
 * @param n_samples Number of samples to predict
 * @return Pointer to array of predicted labels, or NULL on error
 */
int* predict_batch_svm(SVM* model, double** X, int n_samples);

/**
 * Performs k-fold cross-validation to evaluate model performance.
 * @param model Pointer to SVM model (parameters will be copied)
 * @param X Pointer to 2D array of features [n_samples][n_features]
 * @param y Array of labels
 * @param n_samples Number of samples
 * @param k_folds Number of folds for cross-validation
 */
void cross_validate_svm(SVM* model, double** X, int* y, int n_samples, int k_folds);

/**
 * Saves the trained SVM model to a binary file.
 * @param model Pointer to trained SVM model
 * @param filename Path to output file
 */
void save_svm(const SVM* model, const char* filename);

/**
 * Loads an SVM model from a binary file.
 * @param filename Path to model file
 * @return Pointer to loaded SVM model, or NULL on failure
 */
SVM* load_svm(const char* filename);

#endif