#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "../model/data_utils.h"
#include "../model/logistic_regression.h"
#include "../model/svm.h"
#include "../model/ann.h"
#include "../model/boosting_tree.h"

#define TEST_SIZE 0.3
#define K_FOLDS 5

void test_logistic_regression(double** X_train, int* y_train, int n_train,
                              double** X_test, int* y_test, int n_test, int n_features) {
    printf("\n========================================\n");
    printf("Testing Logistic Regression\n");
    printf("========================================\n");
    
    LogisticRegression* model = create_model(n_features);
    if (!model) {
        fprintf(stderr, "Failed to create logistic regression model\n");
        return;
    }
    
    model->learning_rate = 0.1;
    model->max_iter = 2000;
    model->lambda = 0.01;
    model->regularization = REG_L2;
    model->optimizer = OPT_MINIBATCH;
    model->batch_size = 16;
    model->normalize = 1;
    model->early_stopping = 1;
    model->patience = 10;
    model->min_delta = 1e-5;
    model->random_seed = 42;
    
    printf("Training...\n");
    fit(model, X_train, y_train, n_train);
    
    int* predictions = predict_batch(model, X_test, n_test);
    if (!predictions) {
        free_model(model);
        return;
    }
    
    double accuracy = accuracy_score(y_test, predictions, n_test);
    double precision = precision_score(y_test, predictions, n_test);
    double recall = recall_score(y_test, predictions, n_test);
    double f1 = f1_score(y_test, predictions, n_test);
    
    printf("Test Results:\n");
    printf("  Accuracy:  %.4f\n", accuracy);
    printf("  Precision: %.4f\n", precision);
    printf("  Recall:    %.4f\n", recall);
    printf("  F1 Score:  %.4f\n", f1);
    
    // Test cross-validation
    printf("\nCross-validation (%d folds):\n", K_FOLDS);
    cross_validate_lr(model, X_train, y_train, n_train, K_FOLDS);
    
    // Test model save/load
    save_model(model, "logistic_regression_model.bin");
    LogisticRegression* loaded = load_model("logistic_regression_model.bin");
    
    int* loaded_predictions = predict_batch(loaded, X_test, n_test);
    double loaded_accuracy = accuracy_score(y_test, loaded_predictions, n_test);
    printf("\nLoaded model accuracy: %.4f\n", loaded_accuracy);
    
    free(predictions);
    free(loaded_predictions);
    free_model(model);
    free_model(loaded);
}

void test_svm(double** X_train, int* y_train, int n_train,
              double** X_test, int* y_test, int n_test, int n_features) {
    printf("\n========================================\n");
    printf("Testing Support Vector Machine\n");
    printf("========================================\n");
    
    SVM* model = create_svm(n_features);
    if (!model) {
        fprintf(stderr, "Failed to create SVM model\n");
        return;
    }
    
    set_svm_params(model, 1.0, 1e-3, 2000, true);
    model->learning_rate = 0.01;
    model->early_stopping = 1;
    model->patience = 10;
    model->min_delta = 1e-5;
    model->random_seed = 42;
    
    printf("Training...\n");
    fit_svm(model, X_train, y_train, n_train);
    
    int* predictions = predict_batch_svm(model, X_test, n_test);
    if (!predictions) {
        free_svm(model);
        return;
    }
    
    double accuracy = accuracy_score(y_test, predictions, n_test);
    double precision = precision_score(y_test, predictions, n_test);
    double recall = recall_score(y_test, predictions, n_test);
    double f1 = f1_score(y_test, predictions, n_test);
    
    printf("Test Results:\n");
    printf("  Accuracy:  %.4f\n", accuracy);
    printf("  Precision: %.4f\n", precision);
    printf("  Recall:    %.4f\n", recall);
    printf("  F1 Score:  %.4f\n", f1);
    
    // Test cross-validation
    printf("\nCross-validation (%d folds):\n", K_FOLDS);
    cross_validate_svm(model, X_train, y_train, n_train, K_FOLDS);
    
    // Test model save/load
    save_svm(model, "svm_model.bin");
    SVM* loaded = load_svm("svm_model.bin");
    
    int* loaded_predictions = predict_batch_svm(loaded, X_test, n_test);
    double loaded_accuracy = accuracy_score(y_test, loaded_predictions, n_test);
    printf("\nLoaded model accuracy: %.4f\n", loaded_accuracy);
    
    free(predictions);
    free(loaded_predictions);
    free_svm(model);
    free_svm(loaded);
}

void test_neural_network(double** X_train, int* y_train, int n_train,
                         double** X_test, int* y_test, int n_test, int n_features) {
    printf("\n========================================\n");
    printf("Testing Neural Network\n");
    printf("========================================\n");
    
    NeuralNetwork* model = create_nn(n_features, 16, 1);
    if (!model) {
        fprintf(stderr, "Failed to create neural network\n");
        return;
    }
    
    set_nn_params(model, 0.1, 2000, 16, 1, 42);
    set_nn_activation(model, ACTIVATION_RELU);
    
    printf("Training...\n");
    fit_nn(model, X_train, y_train, n_train);
    
    int* predictions = predict_batch_nn(model, X_test, n_test);
    if (!predictions) {
        free_nn(model);
        return;
    }
    
    double accuracy = accuracy_score(y_test, predictions, n_test);
    double precision = precision_score(y_test, predictions, n_test);
    double recall = recall_score(y_test, predictions, n_test);
    double f1 = f1_score(y_test, predictions, n_test);
    
    printf("Test Results:\n");
    printf("  Accuracy:  %.4f\n", accuracy);
    printf("  Precision: %.4f\n", precision);
    printf("  Recall:    %.4f\n", recall);
    printf("  F1 Score:  %.4f\n", f1);
    
    // Test cross-validation
    printf("\nCross-validation (%d folds):\n", K_FOLDS);
    cross_validate_nn(model, X_train, y_train, n_train, K_FOLDS);
    
    // Test model save/load
    save_nn(model, "nn_model.bin");
    NeuralNetwork* loaded = load_nn("nn_model.bin");
    
    int* loaded_predictions = predict_batch_nn(loaded, X_test, n_test);
    double loaded_accuracy = accuracy_score(y_test, loaded_predictions, n_test);
    printf("\nLoaded model accuracy: %.4f\n", loaded_accuracy);
    
    free(predictions);
    free(loaded_predictions);
    free_nn(model);
    free_nn(loaded);
}

void test_boosting_tree(double** X_train, int* y_train, int n_train,
                        double** X_test, int* y_test, int n_test, int n_features) {
    printf("\n========================================\n");
    printf("Testing Boosting Tree (AdaBoost)\n");
    printf("========================================\n");
    
    // Convert data to DenseMatrix format for boosting tree
    DenseMatrix* X_train_mat = create_dense_matrix(n_train, n_features);
    DenseMatrix* X_test_mat = create_dense_matrix(n_test, n_features);
    
    if (!X_train_mat || !X_test_mat) {
        fprintf(stderr, "Failed to create DenseMatrix\n");
        if (X_train_mat) free_dense_matrix(X_train_mat);
        if (X_test_mat) free_dense_matrix(X_test_mat);
        return;
    }
    
    for (int i = 0; i < n_train; i++) {
        for (int j = 0; j < n_features; j++) {
            set_matrix_value(X_train_mat, i, j, X_train[i][j]);
        }
    }
    
    for (int i = 0; i < n_test; i++) {
        for (int j = 0; j < n_features; j++) {
            set_matrix_value(X_test_mat, i, j, X_test[i][j]);
        }
    }
    
    BoostingTree* model = create_boosting_tree(n_features, 100);
    if (!model) {
        fprintf(stderr, "Failed to create boosting tree\n");
        free_dense_matrix(X_train_mat);
        free_dense_matrix(X_test_mat);
        return;
    }
    
    set_boosting_tree_params(model, 0.1, n_features, 32, 0.01, 10);
    model->random_seed = 42;
    
    printf("Training...\n");
    fit_boosting_tree(model, X_train_mat, y_train, n_train, NULL, NULL, 0);
    
    int* predictions = predict_batch_boosting_tree(model, X_test_mat);
    if (!predictions) {
        free_boosting_tree(model);
        free_dense_matrix(X_train_mat);
        free_dense_matrix(X_test_mat);
        return;
    }
    
    double accuracy = accuracy_score(y_test, predictions, n_test);
    double precision = precision_score(y_test, predictions, n_test);
    double recall = recall_score(y_test, predictions, n_test);
    double f1 = f1_score(y_test, predictions, n_test);
    
    printf("Test Results:\n");
    printf("  Accuracy:  %.4f\n", accuracy);
    printf("  Precision: %.4f\n", precision);
    printf("  Recall:    %.4f\n", recall);
    printf("  F1 Score:  %.4f\n", f1);
    
    // Test cross-validation
    printf("\nCross-validation (%d folds):\n", K_FOLDS);
    cross_validate_boosting_tree(model, X_train_mat, y_train, n_train, K_FOLDS);
    
    // Test model save/load
    save_boosting_tree(model, "boosting_tree_model.bin");
    BoostingTree* loaded = load_boosting_tree("boosting_tree_model.bin");
    
    int* loaded_predictions = predict_batch_boosting_tree(loaded, X_test_mat);
    double loaded_accuracy = accuracy_score(y_test, loaded_predictions, n_test);
    printf("\nLoaded model accuracy: %.4f\n", loaded_accuracy);
    
    free(predictions);
    free(loaded_predictions);
    free_boosting_tree(model);
    free_boosting_tree(loaded);
    free_dense_matrix(X_train_mat);
    free_dense_matrix(X_test_mat);
}

// Convert multi-class to binary (class 0 vs others)
void convert_to_binary(int* y, int n_samples) {
    for (int i = 0; i < n_samples; i++) {
        y[i] = (y[i] == 0) ? 0 : 1;
    }
}

int main() {
    printf("========================================\n");
    printf("Machine Learning Algorithm Test Suite\n");
    printf("========================================\n");
    
    // Read dataset
    double** X = NULL;
    int* y = NULL;
    int n_samples = 0;
    int n_features = 0;
    
    printf("\nLoading dataset...\n");
    int ret = read_csv("test_data.csv", &X, &y, &n_samples, &n_features);
    if (ret != 0) {
        fprintf(stderr, "Failed to read CSV file\n");
        return 1;
    }
    
    printf("Dataset loaded: %d samples, %d features\n", n_samples, n_features);
    
    // Normalize features
    normalize_features(X, n_samples, n_features);
    printf("Features normalized\n");
    
    // Convert to binary classification (for SVM and Boosting Tree)
    convert_to_binary(y, n_samples);
    
    // Split into train/test sets
    double** X_train = NULL;
    double** X_test = NULL;
    int* y_train = NULL;
    int* y_test = NULL;
    int n_train = 0;
    int n_test = 0;
    
    train_test_split(X, y, n_samples, TEST_SIZE, &X_train, &X_test, &y_train, &y_test, &n_train, &n_test);
    printf("Train set: %d samples, Test set: %d samples\n", n_train, n_test);
    
    // Run tests
    test_logistic_regression(X_train, y_train, n_train, X_test, y_test, n_test, n_features);
    test_svm(X_train, y_train, n_train, X_test, y_test, n_test, n_features);
    test_neural_network(X_train, y_train, n_train, X_test, y_test, n_test, n_features);
    test_boosting_tree(X_train, y_train, n_train, X_test, y_test, n_test, n_features);
    
    // Cleanup
    printf("\n========================================\n");
    printf("Cleaning up...\n");
    printf("========================================\n");
    
    for (int i = 0; i < n_samples; i++) {
        free(X[i]);
    }
    free(X);
    free(y);
    
    // Note: X_train/X_test and y_train/y_test share pointers with X/y, so we don't free them separately
    
    printf("\nAll tests completed!\n");
    return 0;
}