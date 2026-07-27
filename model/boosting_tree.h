#ifndef BOOSTING_TREE_H
#define BOOSTING_TREE_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include <time.h>

#define DEFAULT_LEARNING_RATE 0.1
#define DEFAULT_N_ESTIMATORS 100
#define DEFAULT_N_BINS 32
#define DEFAULT_MIN_SPLIT_GAIN 0.01
#define DEFAULT_EARLY_STOPPING_ROUNDS 10
#define DEFAULT_MAX_DEPTH 1
#define EPSILON 1e-10
#define MIN_SAMPLES_SPLIT 2

typedef struct {
    double* data;
    int n_samples;
    int n_features;
} DenseMatrix;

typedef struct {
    int feature_index;
    double threshold;
    double left_value;
    double right_value;
    double error;
    double alpha;
    double split_gain;
} DecisionStump;

typedef struct {
    int n_features;
    int n_estimators;
    int actual_n_estimators;
    double learning_rate;
    DecisionStump* stumps;
    int max_features;
    int n_bins;
    double** histograms;
    double* feature_mins;
    double* feature_maxs;
    double min_split_gain;
    int early_stopping_rounds;
    double* validation_scores;
    unsigned int random_seed;
    bool is_trained;
} BoostingTree;

/**
 * Creates a new dense matrix with the specified dimensions.
 * @param n_samples Number of rows
 * @param n_features Number of columns
 * @return Pointer to newly allocated DenseMatrix, or NULL on failure
 */
DenseMatrix* create_dense_matrix(int n_samples, int n_features);

/**
 * Frees all memory allocated for the dense matrix.
 * @param mat Pointer to DenseMatrix to free
 */
void free_dense_matrix(DenseMatrix* mat);

/**
 * Sets a value at the specified row and column in the matrix.
 * @param mat Pointer to DenseMatrix
 * @param row Row index
 * @param col Column index
 * @param value Value to set
 */
void set_matrix_value(DenseMatrix* mat, int row, int col, double value);

/**
 * Gets the value at the specified row and column in the matrix.
 * @param mat Pointer to DenseMatrix
 * @param row Row index
 * @param col Column index
 * @return Value at the specified position
 */
double get_matrix_value(DenseMatrix* mat, int row, int col);

/**
 * Creates a new boosting tree model with the specified configuration.
 * @param n_features Number of input features
 * @param n_estimators Number of decision stumps (estimators)
 * @return Pointer to newly allocated BoostingTree, or NULL on failure
 */
BoostingTree* create_boosting_tree(int n_features, int n_estimators);

/**
 * Sets boosting tree model parameters.
 * @param bt Pointer to BoostingTree model
 * @param learning_rate Learning rate for gradient descent
 * @param max_features Maximum features to consider at each split
 * @param n_bins Number of bins for histogram-based splitting
 * @param min_split_gain Minimum gain required to make a split
 * @param early_stopping_rounds Number of rounds without improvement before stopping
 */
void set_boosting_tree_params(BoostingTree* bt, double learning_rate, int max_features,
                             int n_bins, double min_split_gain, int early_stopping_rounds);

/**
 * Trains the boosting tree model using AdaBoost algorithm.
 * @param bt Pointer to BoostingTree model
 * @param X Pointer to training features DenseMatrix
 * @param y Array of training labels
 * @param n_samples Number of training samples
 * @param X_val Optional validation features DenseMatrix (can be NULL)
 * @param y_val Optional validation labels (can be NULL)
 * @param n_val Number of validation samples (0 if no validation)
 */
void fit_boosting_tree(BoostingTree* bt, DenseMatrix* X, int* y, int n_samples,
                      DenseMatrix* X_val, int* y_val, int n_val);

/**
 * Predicts the class label for a single sample.
 * @param bt Pointer to trained BoostingTree model
 * @param x Pointer to feature array of size n_features
 * @return Predicted class label (0 or 1), or -1 on error
 */
int predict_boosting_tree(BoostingTree* bt, double* x);

/**
 * Predicts class labels for multiple samples.
 * @param bt Pointer to trained BoostingTree model
 * @param X Pointer to features DenseMatrix
 * @return Pointer to array of predicted labels, or NULL on error
 */
int* predict_batch_boosting_tree(BoostingTree* bt, DenseMatrix* X);

/**
 * Frees all memory allocated for the boosting tree model.
 * @param bt Pointer to BoostingTree to free
 */
void free_boosting_tree(BoostingTree* bt);

/**
 * Performs k-fold cross-validation to evaluate model performance.
 * @param bt Pointer to BoostingTree model (parameters will be copied)
 * @param X Pointer to features DenseMatrix
 * @param y Array of labels
 * @param n_samples Number of samples
 * @param k_folds Number of folds for cross-validation
 */
void cross_validate_boosting_tree(BoostingTree* bt, DenseMatrix* X, int* y, int n_samples, int k_folds);

/**
 * Saves the trained boosting tree model to a binary file.
 * @param bt Pointer to trained BoostingTree model
 * @param filename Path to output file
 */
void save_boosting_tree(const BoostingTree* bt, const char* filename);

/**
 * Loads a boosting tree model from a binary file.
 * @param filename Path to model file
 * @return Pointer to loaded BoostingTree model, or NULL on failure
 */
BoostingTree* load_boosting_tree(const char* filename);

#endif