#ifndef DATA_UTILS_H
#define DATA_UTILS_H

#include <math.h>

/**
 * Computes the sign of a value.
 * @param x Input value
 * @return 1 if x > 0, -1 if x < 0, 0 if x == 0
 */
double sgn(double x);

/**
 * Computes the sigmoid activation function.
 * @param z Input value
 * @return Sigmoid of z, clamped to avoid overflow
 */
double sigmoid(double z);

/**
 * Computes the mean squared error between targets and predictions.
 * @param targets Array of target values
 * @param predictions Array of predicted values
 * @param n_samples Number of samples
 * @return Mean squared error
 */
double mean_squared_error(double* targets, double* predictions, int n_samples);

/**
 * Shuffles the data pointers while maintaining correspondence between X and y.
 * @param X Pointer to pointer to 2D array of features
 * @param y Pointer to pointer to array of labels
 * @param n Number of samples
 */
void shuffle_pointers(double*** X, int** y, int n);

/**
 * Splits data into training and test sets with stratified sampling.
 * @param X Pointer to 2D array of features
 * @param y Array of labels
 * @param n_samples Total number of samples
 * @param test_size Proportion of data to use for testing (0.0 to 1.0)
 * @param X_train Pointer to store training features
 * @param X_test Pointer to store test features
 * @param y_train Pointer to store training labels
 * @param y_test Pointer to store test labels
 * @param n_train Pointer to store number of training samples
 * @param n_test Pointer to store number of test samples
 */
void train_test_split(double** X, int* y, int n_samples, double test_size,
                      double*** X_train, double*** X_test,
                      int** y_train, int** y_test, int* n_train, int* n_test);

/**
 * Reads data from a CSV file.
 * @param filename Path to CSV file
 * @param X Pointer to store 2D array of features
 * @param y Pointer to store array of labels
 * @param n_samples Pointer to store number of samples
 * @param n_features Pointer to store number of features
 * @return 0 on success, -1 on failure
 */
int read_csv(const char* filename, double*** X, int** y, int* n_samples, int* n_features);

/**
 * Normalizes features using z-score standardization.
 * @param X Pointer to 2D array of features
 * @param n_samples Number of samples
 * @param n_features Number of features
 */
void normalize_features(double** X, int n_samples, int n_features);

/**
 * Computes classification accuracy.
 * @param y_true Array of true labels
 * @param y_pred Array of predicted labels
 * @param n_samples Number of samples
 * @return Accuracy score (0.0 to 1.0)
 */
double accuracy_score(int* y_true, int* y_pred, int n_samples);

/**
 * Computes classification precision.
 * @param y_true Array of true labels
 * @param y_pred Array of predicted labels
 * @param n_samples Number of samples
 * @return Precision score (0.0 to 1.0)
 */
double precision_score(int* y_true, int* y_pred, int n_samples);

/**
 * Computes classification recall.
 * @param y_true Array of true labels
 * @param y_pred Array of predicted labels
 * @param n_samples Number of samples
 * @return Recall score (0.0 to 1.0)
 */
double recall_score(int* y_true, int* y_pred, int n_samples);

/**
 * Computes the F1 score (harmonic mean of precision and recall).
 * @param y_true Array of true labels
 * @param y_pred Array of predicted labels
 * @param n_samples Number of samples
 * @return F1 score (0.0 to 1.0)
 */
double f1_score(int* y_true, int* y_pred, int n_samples);

#endif // DATA_UTILS_H