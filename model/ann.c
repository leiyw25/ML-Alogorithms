#include "ann.h"
#include "data_utils.h"

// Sigmoid derivative
static double sigmoid_derivative(double x) {
    double s = sigmoid(x);
    return s * (1.0 - s);
}

// ReLU activation function
static double relu(double x) {
    return x > 0 ? x : 0;
}

// ReLU derivative
static double relu_derivative(double x) {
    return x > 0 ? 1.0 : 0.0;
}

// Tanh activation function
static double tanh_activation(double x) {
    return tanh(x);
}

// Tanh derivative
static double tanh_derivative(double x) {
    double t = tanh(x);
    return 1.0 - t * t;
}

// Apply activation function
static double activate(double x, ActivationType type) {
    switch (type) {
        case ACTIVATION_RELU:
            return relu(x);
        case ACTIVATION_TANH:
            return tanh_activation(x);
        case ACTIVATION_SIGMOID:
        default:
            return sigmoid(x);
    }
}

// Apply activation derivative
static double activate_derivative(double x, ActivationType type) {
    switch (type) {
        case ACTIVATION_RELU:
            return relu_derivative(x);
        case ACTIVATION_TANH:
            return tanh_derivative(x);
        case ACTIVATION_SIGMOID:
        default:
            return sigmoid_derivative(x);
    }
}

// Create neural network
NeuralNetwork* create_nn(int n_input, int n_hidden, int n_output) {
    if (n_input <= 0 || n_hidden <= 0 || n_output <= 0) {
        fprintf(stderr, "Error: Invalid neural network dimensions (n_input=%d, n_hidden=%d, n_output=%d)\n", 
                n_input, n_hidden, n_output);
        return NULL;
    }
    
    NeuralNetwork* nn = (NeuralNetwork*)malloc(sizeof(NeuralNetwork));
    if (!nn) {
        fprintf(stderr, "Error: Failed to allocate memory for NeuralNetwork\n");
        return NULL;
    }
    
    nn->n_input = n_input;
    nn->n_hidden = n_hidden;
    nn->n_output = n_output;
    
    // Initialize weights and biases to NULL first
    nn->W1 = NULL;
    nn->b1 = NULL;
    nn->W2 = NULL;
    nn->b2 = NULL;
    
    // Allocate weights with proper error handling
    nn->W1 = (double*)malloc(n_input * n_hidden * sizeof(double));
    if (!nn->W1) {
        fprintf(stderr, "Error: Failed to allocate memory for W1\n");
        free_nn(nn);
        return NULL;
    }
    
    nn->b1 = (double*)malloc(n_hidden * sizeof(double));
    if (!nn->b1) {
        fprintf(stderr, "Error: Failed to allocate memory for b1\n");
        free_nn(nn);
        return NULL;
    }
    
    nn->W2 = (double*)malloc(n_hidden * n_output * sizeof(double));
    if (!nn->W2) {
        fprintf(stderr, "Error: Failed to allocate memory for W2\n");
        free_nn(nn);
        return NULL;
    }
    
    nn->b2 = (double*)malloc(n_output * sizeof(double));
    if (!nn->b2) {
        fprintf(stderr, "Error: Failed to allocate memory for b2\n");
        free_nn(nn);
        return NULL;
    }
    
    // Set default parameters
    nn->learning_rate = DEFAULT_LEARNING_RATE;
    nn->max_iter = DEFAULT_MAX_ITER;
    nn->batch_size = DEFAULT_BATCH_SIZE;
    nn->verbose = DEFAULT_VERBOSE;
    nn->random_seed = DEFAULT_RANDOM_SEED;
    nn->is_trained = false;
    nn->activation = ACTIVATION_SIGMOID;
    
    // Initialize weights using Xavier initialization
    srand(nn->random_seed);
    double scale1 = sqrt(6.0 / (n_input + n_hidden));
    double scale2 = sqrt(6.0 / (n_hidden + n_output));
    
    for (int i = 0; i < n_input * n_hidden; i++) {
        nn->W1[i] = scale1 * (2.0 * ((double)rand() / RAND_MAX) - 1.0);
    }
    
    for (int i = 0; i < n_hidden; i++) {
        nn->b1[i] = 0.0;
    }
    
    for (int i = 0; i < n_hidden * n_output; i++) {
        nn->W2[i] = scale2 * (2.0 * ((double)rand() / RAND_MAX) - 1.0);
    }
    
    for (int i = 0; i < n_output; i++) {
        nn->b2[i] = 0.0;
    }
    
    return nn;
}

// Set neural network parameters
void set_nn_params(NeuralNetwork* nn, double learning_rate, int max_iter, 
                   int batch_size, int verbose, unsigned int random_seed) {
    if (!nn) {
        fprintf(stderr, "Warning: set_nn_params called with NULL neural network\n");
        return;
    }
    
    if (learning_rate <= 0) {
        fprintf(stderr, "Warning: Invalid learning rate %.6f, using default %.6f\n", 
                learning_rate, DEFAULT_LEARNING_RATE);
        nn->learning_rate = DEFAULT_LEARNING_RATE;
    } else {
        nn->learning_rate = learning_rate;
    }
    
    if (max_iter <= 0) {
        fprintf(stderr, "Warning: Invalid max_iter %d, using default %d\n", 
                max_iter, DEFAULT_MAX_ITER);
        nn->max_iter = DEFAULT_MAX_ITER;
    } else {
        nn->max_iter = max_iter;
    }
    
    if (batch_size <= 0) {
        fprintf(stderr, "Warning: Invalid batch_size %d, using default %d\n", 
                batch_size, DEFAULT_BATCH_SIZE);
        nn->batch_size = DEFAULT_BATCH_SIZE;
    } else {
        nn->batch_size = batch_size;
    }
    
    nn->verbose = verbose;
    nn->random_seed = random_seed;
}

// Set activation function type
void set_nn_activation(NeuralNetwork* nn, ActivationType activation) {
    if (!nn) {
        fprintf(stderr, "Warning: set_nn_activation called with NULL neural network\n");
        return;
    }
    nn->activation = activation;
}

// Forward propagation
static void forward_propagation(NeuralNetwork* nn, double* x, double* hidden, 
                                double* hidden_pre, double* output, double* output_pre) {
    if (!nn || !x || !hidden || !hidden_pre || !output || !output_pre) {
        fprintf(stderr, "Error: NULL pointer in forward_propagation\n");
        return;
    }
    
    // Compute hidden layer
    for (int j = 0; j < nn->n_hidden; j++) {
        hidden_pre[j] = nn->b1[j];
        for (int i = 0; i < nn->n_input; i++) {
            hidden_pre[j] += x[i] * nn->W1[i * nn->n_hidden + j];
        }
        hidden[j] = activate(hidden_pre[j], nn->activation);
    }
    
    // Compute output layer
    for (int k = 0; k < nn->n_output; k++) {
        output_pre[k] = nn->b2[k];
        for (int j = 0; j < nn->n_hidden; j++) {
            output_pre[k] += hidden[j] * nn->W2[j * nn->n_output + k];
        }
        output[k] = sigmoid(output_pre[k]);
    }
}

// Train neural network
int fit_nn(NeuralNetwork* nn, double** X, int* y, int n_samples) {
    if (!nn || !X || !y || n_samples <= 0) {
        fprintf(stderr, "Error: Invalid parameters in fit_nn (nn=%p, X=%p, y=%p, n_samples=%d)\n", 
                (void*)nn, (void*)X, (void*)y, n_samples);
        return -1;
    }
    
    if (nn->batch_size > n_samples) {
        fprintf(stderr, "Warning: batch_size (%d) > n_samples (%d), adjusting batch_size\n", 
                nn->batch_size, n_samples);
        nn->batch_size = n_samples;
    }
    
    // Set random seed for reproducibility
    srand(nn->random_seed);
    
    int n_batches = (n_samples + nn->batch_size - 1) / nn->batch_size;
    
    // Pre-allocate memory outside loops for efficiency
    double* hidden = (double*)malloc(nn->n_hidden * sizeof(double));
    double* hidden_pre = (double*)malloc(nn->n_hidden * sizeof(double));
    double* output = (double*)malloc(nn->n_output * sizeof(double));
    double* output_pre = (double*)malloc(nn->n_output * sizeof(double));
    
    double* dW1 = (double*)calloc(nn->n_input * nn->n_hidden, sizeof(double));
    double* db1 = (double*)calloc(nn->n_hidden, sizeof(double));
    double* dW2 = (double*)calloc(nn->n_hidden * nn->n_output, sizeof(double));
    double* db2 = (double*)calloc(nn->n_output, sizeof(double));
    
    if (!hidden || !hidden_pre || !output || !output_pre || 
        !dW1 || !db1 || !dW2 || !db2) {
        fprintf(stderr, "Error: Failed to allocate memory for training buffers\n");
        free(hidden); free(hidden_pre); free(output); free(output_pre);
        free(dW1); free(db1); free(dW2); free(db2);
        return -1;
    }
    
    for (int iter = 0; iter < nn->max_iter; iter++) {
        double total_loss = 0.0;
        
        for (int batch = 0; batch < n_batches; batch++) {
            int start_idx = batch * nn->batch_size;
            int end_idx = (batch + 1) * nn->batch_size;
            if (end_idx > n_samples) end_idx = n_samples;
            int current_batch_size = end_idx - start_idx;
            
            if (current_batch_size <= 0) continue;
            
            // Reset gradients
            memset(dW1, 0, nn->n_input * nn->n_hidden * sizeof(double));
            memset(db1, 0, nn->n_hidden * sizeof(double));
            memset(dW2, 0, nn->n_hidden * nn->n_output * sizeof(double));
            memset(db2, 0, nn->n_output * sizeof(double));
            
            // Process each sample in batch
            for (int sample_idx = start_idx; sample_idx < end_idx; sample_idx++) {
                double* x = X[sample_idx];
                int target = y[sample_idx];
                
                // Forward propagation
                forward_propagation(nn, x, hidden, hidden_pre, output, output_pre);
                
                // Compute loss (cross-entropy)
                double loss = 0.0;
                double t;
                
                if (nn->n_output == 1) {
                    // Binary classification: target is 0 or 1
                    t = (double)target;
                    loss -= t * log(output[0] + 1e-10) + (1.0 - t) * log(1.0 - output[0] + 1e-10);
                } else {
                    // Multi-class classification: target is class index
                    for (int k = 0; k < nn->n_output; k++) {
                        t = (k == target) ? 1.0 : 0.0;
                        loss -= t * log(output[k] + 1e-10) + (1.0 - t) * log(1.0 - output[k] + 1e-10);
                    }
                }
                total_loss += loss;
                
                // Backward propagation - compute deltas for each output
                double* delta_output = (double*)malloc(nn->n_output * sizeof(double));
                if (!delta_output) {
                    fprintf(stderr, "Error: Failed to allocate delta_output\n");
                    free(hidden); free(hidden_pre); free(output); free(output_pre);
                    free(dW1); free(db1); free(dW2); free(db2);
                    return -1;
                }
                
                if (nn->n_output == 1) {
                    // Binary classification
                    delta_output[0] = output[0] - (double)target;
                } else {
                    // Multi-class classification
                    for (int k = 0; k < nn->n_output; k++) {
                        t = (k == target) ? 1.0 : 0.0;
                        delta_output[k] = output[k] - t;
                    }
                }
                
                // Accumulate output layer gradients
                for (int k = 0; k < nn->n_output; k++) {
                    db2[k] += delta_output[k];
                    for (int j = 0; j < nn->n_hidden; j++) {
                        dW2[j * nn->n_output + k] += delta_output[k] * hidden[j];
                    }
                }
                
                // Compute hidden layer deltas
                double* delta_hidden = (double*)malloc(nn->n_hidden * sizeof(double));
                if (!delta_hidden) {
                    fprintf(stderr, "Error: Failed to allocate delta_hidden\n");
                    free(delta_output);
                    free(hidden); free(hidden_pre); free(output); free(output_pre);
                    free(dW1); free(db1); free(dW2); free(db2);
                    return -1;
                }
                
                for (int j = 0; j < nn->n_hidden; j++) {
                    double error_hidden = 0.0;
                    for (int k = 0; k < nn->n_output; k++) {
                        error_hidden += delta_output[k] * nn->W2[j * nn->n_output + k];
                    }
                    delta_hidden[j] = error_hidden * activate_derivative(hidden_pre[j], nn->activation);
                }
                
                // Accumulate hidden layer gradients
                for (int j = 0; j < nn->n_hidden; j++) {
                    db1[j] += delta_hidden[j];
                    for (int i = 0; i < nn->n_input; i++) {
                        dW1[i * nn->n_hidden + j] += delta_hidden[j] * x[i];
                    }
                }
                
                free(delta_output);
                free(delta_hidden);
            }
            
            // Update weights and biases
            double lr = nn->learning_rate / current_batch_size;
            for (int j = 0; j < nn->n_input * nn->n_hidden; j++) {
                nn->W1[j] -= lr * dW1[j];
            }
            for (int j = 0; j < nn->n_hidden; j++) {
                nn->b1[j] -= lr * db1[j];
            }
            for (int j = 0; j < nn->n_hidden * nn->n_output; j++) {
                nn->W2[j] -= lr * dW2[j];
            }
            for (int j = 0; j < nn->n_output; j++) {
                nn->b2[j] -= lr * db2[j];
            }
        }
        
        // Print training progress
        if (nn->verbose && (iter % 100 == 0 || iter == nn->max_iter - 1)) {
            printf("Iteration %d/%d, Loss: %.6f\n", iter + 1, nn->max_iter, total_loss / n_samples);
        }
    }
    
    // Cleanup
    free(hidden);
    free(hidden_pre);
    free(output);
    free(output_pre);
    free(dW1);
    free(db1);
    free(dW2);
    free(db2);
    
    nn->is_trained = true;
    return 0;
}

// Predict single sample
int predict_nn(NeuralNetwork* nn, double* x) {
    if (!nn || !x) {
        fprintf(stderr, "Error: NULL pointer in predict_nn\n");
        return -1;
    }
    
    if (!nn->is_trained) {
        fprintf(stderr, "Warning: Predicting with untrained neural network\n");
    }
    
    // Pre-allocate buffers once
    static double* hidden = NULL;
    static double* output = NULL;
    static int prev_hidden = 0;
    static int prev_output = 0;
    
    // Reallocate if dimensions changed
    if (prev_hidden != nn->n_hidden) {
        free(hidden);
        hidden = (double*)malloc(nn->n_hidden * sizeof(double));
        prev_hidden = nn->n_hidden;
    }
    if (prev_output != nn->n_output) {
        free(output);
        output = (double*)malloc(nn->n_output * sizeof(double));
        prev_output = nn->n_output;
    }
    
    if (!hidden || !output) {
        fprintf(stderr, "Error: Failed to allocate memory for prediction\n");
        return -1;
    }
    
    double* hidden_pre = (double*)malloc(nn->n_hidden * sizeof(double));
    double* output_pre = (double*)malloc(nn->n_output * sizeof(double));
    
    if (!hidden_pre || !output_pre) {
        fprintf(stderr, "Error: Failed to allocate memory for prediction\n");
        free(hidden_pre);
        free(output_pre);
        return -1;
    }
    
    forward_propagation(nn, x, hidden, hidden_pre, output, output_pre);
    
    free(hidden_pre);
    free(output_pre);
    
    // For binary classification (n_output == 1), use threshold
    if (nn->n_output == 1) {
        return (output[0] >= 0.5) ? 1 : 0;
    }
    
    // For multi-class classification, return argmax
    int prediction = 0;
    double max_val = output[0];
    for (int k = 1; k < nn->n_output; k++) {
        if (output[k] > max_val) {
            max_val = output[k];
            prediction = k;
        }
    }
    
    return prediction;
}

// Batch prediction
int* predict_batch_nn(NeuralNetwork* nn, double** X, int n_samples) {
    if (!nn || !X || n_samples <= 0) {
        fprintf(stderr, "Error: Invalid parameters in predict_batch_nn\n");
        return NULL;
    }
    
    int* predictions = (int*)malloc(n_samples * sizeof(int));
    if (!predictions) {
        fprintf(stderr, "Error: Failed to allocate memory for predictions\n");
        return NULL;
    }
    
    for (int i = 0; i < n_samples; i++) {
        predictions[i] = predict_nn(nn, X[i]);
    }
    
    return predictions;
}

// Cross-validation
void cross_validate_nn(NeuralNetwork* nn, double** X, int* y, int n_samples, int k_folds) {
    if (!nn || !X || !y || n_samples <= 0 || k_folds <= 0) {
        fprintf(stderr, "Error: Invalid parameters in cross_validate_nn\n");
        return;
    }
    
    if (k_folds > n_samples) {
        fprintf(stderr, "Warning: k_folds (%d) > n_samples (%d), setting k_folds = n_samples\n", 
                k_folds, n_samples);
        k_folds = n_samples;
    }
    
    FILE* log_file = fopen("log\\ann_cv_results.log", "w");
    if (!log_file) {
        fprintf(stderr, "Warning: Failed to open log file log\\ann_cv_results.log for writing\n");
    }
    
    int fold_size = n_samples / k_folds;
    int* indices = (int*)malloc(n_samples * sizeof(int));
    if (!indices) {
        fprintf(stderr, "Error: Failed to allocate memory for indices\n");
        if (log_file) fclose(log_file);
        return;
    }
    
    // Initialize indices
    for (int i = 0; i < n_samples; i++) {
        indices[i] = i;
    }
    
    // Shuffle indices
    srand(nn->random_seed);
    for (int i = n_samples - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int temp = indices[i];
        indices[i] = indices[j];
        indices[j] = temp;
    }
    
    // Store metrics for each fold
    double* accuracies = (double*)malloc(k_folds * sizeof(double));
    double* precisions = (double*)malloc(k_folds * sizeof(double));
    double* recalls = (double*)malloc(k_folds * sizeof(double));
    double* f1_scores = (double*)malloc(k_folds * sizeof(double));
    int* tp = (int*)malloc(k_folds * sizeof(int));
    int* tn = (int*)malloc(k_folds * sizeof(int));
    int* fp = (int*)malloc(k_folds * sizeof(int));
    int* fn = (int*)malloc(k_folds * sizeof(int));
    
    if (!accuracies || !precisions || !recalls || !f1_scores || !tp || !tn || !fp || !fn) {
        fprintf(stderr, "Error: Failed to allocate memory for cross-validation metrics\n");
        free(indices);
        free(accuracies); free(precisions); free(recalls); free(f1_scores);
        free(tp); free(tn); free(fp); free(fn);
        if (log_file) fclose(log_file);
        return;
    }
    
    for (int fold = 0; fold < k_folds; fold++) {
        // Create train and test splits
        int test_start = fold * fold_size;
        int test_end = (fold == k_folds - 1) ? n_samples : (fold + 1) * fold_size;
        int test_size = test_end - test_start;
        int train_size = n_samples - test_size;
        
        // Allocate training data
        double** X_train = (double**)malloc(train_size * sizeof(double*));
        int* y_train = (int*)malloc(train_size * sizeof(int));
        double** X_test = (double**)malloc(test_size * sizeof(double*));
        int* y_test = (int*)malloc(test_size * sizeof(int));
        
        if (!X_train || !y_train || !X_test || !y_test) {
            fprintf(stderr, "Error: Failed to allocate memory for fold %d\n", fold);
            free(indices);
            free(accuracies); free(precisions); free(recalls); free(f1_scores);
            free(tp); free(tn); free(fp); free(fn);
            free(X_train); free(y_train); free(X_test); free(y_test);
            if (log_file) fclose(log_file);
            return;
        }
        
        int train_idx = 0, test_idx = 0;
        for (int i = 0; i < n_samples; i++) {
            int orig_idx = indices[i];
            if (i >= test_start && i < test_end) {
                X_test[test_idx] = X[orig_idx];
                y_test[test_idx] = y[orig_idx];
                test_idx++;
            } else {
                X_train[train_idx] = X[orig_idx];
                y_train[train_idx] = y[orig_idx];
                train_idx++;
            }
        }
        
        // Train on this fold
        NeuralNetwork* fold_nn = create_nn(nn->n_input, nn->n_hidden, nn->n_output);
        set_nn_params(fold_nn, nn->learning_rate, nn->max_iter, nn->batch_size, 0, nn->random_seed + fold);
        set_nn_activation(fold_nn, nn->activation);
        
        fit_nn(fold_nn, X_train, y_train, train_size);
        
        // Evaluate on test set
        int correct = 0;
        tp[fold] = 0; tn[fold] = 0; fp[fold] = 0; fn[fold] = 0;
        
        for (int i = 0; i < test_size; i++) {
            int pred = predict_nn(fold_nn, X_test[i]);
            int actual = y_test[i];
            
            if (pred == actual) correct++;
            
            if (nn->n_output == 1) {
                // Binary classification metrics
                if (pred == 1 && actual == 1) tp[fold]++;
                else if (pred == 0 && actual == 0) tn[fold]++;
                else if (pred == 1 && actual == 0) fp[fold]++;
                else if (pred == 0 && actual == 1) fn[fold]++;
            }
        }
        
        // Calculate metrics
        accuracies[fold] = (double)correct / test_size;
        precisions[fold] = (tp[fold] + fp[fold] > 0) ? (double)tp[fold] / (tp[fold] + fp[fold]) : 0.0;
        recalls[fold] = (tp[fold] + fn[fold] > 0) ? (double)tp[fold] / (tp[fold] + fn[fold]) : 0.0;
        f1_scores[fold] = (precisions[fold] + recalls[fold] > 0) ? 
                          2 * precisions[fold] * recalls[fold] / (precisions[fold] + recalls[fold]) : 0.0;
        
        printf("Fold %d - Accuracy: %.4f, Precision: %.4f, Recall: %.4f, F1: %.4f (TP:%d TN:%d FP:%d FN:%d)\n", 
               fold, accuracies[fold], precisions[fold], recalls[fold], f1_scores[fold],
               tp[fold], tn[fold], fp[fold], fn[fold]);
        
        if (log_file) {
            fprintf(log_file, "Fold %d - Accuracy: %.4f, Precision: %.4f, Recall: %.4f, F1: %.4f (TP:%d TN:%d FP:%d FN:%d)\n", 
                    fold, accuracies[fold], precisions[fold], recalls[fold], f1_scores[fold],
                    tp[fold], tn[fold], fp[fold], fn[fold]);
        }
        
        // Cleanup
        free_nn(fold_nn);
        free(X_train);
        free(y_train);
        free(X_test);
        free(y_test);
    }
    
    // Compute statistics
    double mean_acc = 0.0, mean_precision = 0.0, mean_recall = 0.0, mean_f1 = 0.0;
    for (int i = 0; i < k_folds; i++) {
        mean_acc += accuracies[i];
        mean_precision += precisions[i];
        mean_recall += recalls[i];
        mean_f1 += f1_scores[i];
    }
    mean_acc /= k_folds;
    mean_precision /= k_folds;
    mean_recall /= k_folds;
    mean_f1 /= k_folds;
    
    double std_acc = 0.0, std_precision = 0.0, std_recall = 0.0, std_f1 = 0.0;
    for (int i = 0; i < k_folds; i++) {
        std_acc += (accuracies[i] - mean_acc) * (accuracies[i] - mean_acc);
        std_precision += (precisions[i] - mean_precision) * (precisions[i] - mean_precision);
        std_recall += (recalls[i] - mean_recall) * (recalls[i] - mean_recall);
        std_f1 += (f1_scores[i] - mean_f1) * (f1_scores[i] - mean_f1);
    }
    std_acc = sqrt(std_acc / k_folds);
    std_precision = sqrt(std_precision / k_folds);
    std_recall = sqrt(std_recall / k_folds);
    std_f1 = sqrt(std_f1 / k_folds);
    
    printf("\n=== Neural Network Cross-Validation Summary ===\n");
    printf("Mean Accuracy: %.4f (+/- %.4f)\n", mean_acc, std_acc);
    printf("Mean Precision: %.4f (+/- %.4f)\n", mean_precision, std_precision);
    printf("Mean Recall: %.4f (+/- %.4f)\n", mean_recall, std_recall);
    printf("Mean F1 Score: %.4f (+/- %.4f)\n", mean_f1, std_f1);
    
    int total_correct = 0;
    for (int i = 0; i < k_folds; i++) {
        total_correct += tp[i] + tn[i];
    }
    printf("Total Samples: %d, Correct: %d\n", n_samples, total_correct);
    
    if (log_file) {
        fprintf(log_file, "\n=== Neural Network Cross-Validation Summary ===\n");
        fprintf(log_file, "Mean Accuracy: %.4f (+/- %.4f)\n", mean_acc, std_acc);
        fprintf(log_file, "Mean Precision: %.4f (+/- %.4f)\n", mean_precision, std_precision);
        fprintf(log_file, "Mean Recall: %.4f (+/- %.4f)\n", mean_recall, std_recall);
        fprintf(log_file, "Mean F1 Score: %.4f (+/- %.4f)\n", mean_f1, std_f1);
        fprintf(log_file, "Total Samples: %d, Correct: %d\n", n_samples, total_correct);
        fprintf(log_file, "Cross-validation completed\n");
        fclose(log_file);
        printf("Cross-validation results saved to ann_cv_results.log\n");
    }
    
    // Cleanup
    free(indices);
    free(accuracies);
    free(precisions);
    free(recalls);
    free(f1_scores);
    free(tp);
    free(tn);
    free(fp);
    free(fn);
}

// Save neural network to file
void save_nn(const NeuralNetwork* nn, const char* filename) {
    if (!nn || !filename) {
        fprintf(stderr, "Error: Invalid parameters in save_nn\n");
        return;
    }
    
    FILE* fp = fopen(filename, "wb");
    if (!fp) {
        fprintf(stderr, "Error: Failed to open file %s for writing\n", filename);
        return;
    }
    
    // Write header
    int magic = 0x4E4E4554; // "NNET"
    fwrite(&magic, sizeof(int), 1, fp);
    
    // Write parameters
    fwrite(&nn->n_input, sizeof(int), 1, fp);
    fwrite(&nn->n_hidden, sizeof(int), 1, fp);
    fwrite(&nn->n_output, sizeof(int), 1, fp);
    fwrite(&nn->learning_rate, sizeof(double), 1, fp);
    fwrite(&nn->max_iter, sizeof(int), 1, fp);
    fwrite(&nn->batch_size, sizeof(int), 1, fp);
    fwrite(&nn->verbose, sizeof(int), 1, fp);
    fwrite(&nn->random_seed, sizeof(unsigned int), 1, fp);
    fwrite(&nn->is_trained, sizeof(bool), 1, fp);
    fwrite(&nn->activation, sizeof(ActivationType), 1, fp);
    
    // Write weights and biases
    fwrite(nn->W1, sizeof(double), nn->n_input * nn->n_hidden, fp);
    fwrite(nn->b1, sizeof(double), nn->n_hidden, fp);
    fwrite(nn->W2, sizeof(double), nn->n_hidden * nn->n_output, fp);
    fwrite(nn->b2, sizeof(double), nn->n_output, fp);
    
    fclose(fp);
}

// Load neural network from file
NeuralNetwork* load_nn(const char* filename) {
    if (!filename) {
        fprintf(stderr, "Error: Invalid filename in load_nn\n");
        return NULL;
    }
    
    FILE* fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "Error: Failed to open file %s for reading\n", filename);
        return NULL;
    }
    
    // Read header
    int magic;
    fread(&magic, sizeof(int), 1, fp);
    if (magic != 0x4E4E4554) {
        fprintf(stderr, "Error: Invalid file format in %s\n", filename);
        fclose(fp);
        return NULL;
    }
    
    // Read parameters
    int n_input, n_hidden, n_output;
    fread(&n_input, sizeof(int), 1, fp);
    fread(&n_hidden, sizeof(int), 1, fp);
    fread(&n_output, sizeof(int), 1, fp);
    
    NeuralNetwork* nn = create_nn(n_input, n_hidden, n_output);
    if (!nn) {
        fclose(fp);
        return NULL;
    }
    
    fread(&nn->learning_rate, sizeof(double), 1, fp);
    fread(&nn->max_iter, sizeof(int), 1, fp);
    fread(&nn->batch_size, sizeof(int), 1, fp);
    fread(&nn->verbose, sizeof(int), 1, fp);
    fread(&nn->random_seed, sizeof(unsigned int), 1, fp);
    fread(&nn->is_trained, sizeof(bool), 1, fp);
    fread(&nn->activation, sizeof(ActivationType), 1, fp);
    
    // Read weights and biases
    fread(nn->W1, sizeof(double), nn->n_input * nn->n_hidden, fp);
    fread(nn->b1, sizeof(double), nn->n_hidden, fp);
    fread(nn->W2, sizeof(double), nn->n_hidden * nn->n_output, fp);
    fread(nn->b2, sizeof(double), nn->n_output, fp);
    
    fclose(fp);
    return nn;
}

// Free neural network
void free_nn(NeuralNetwork* nn) {
    if (nn) {
        if (nn->W1) free(nn->W1);
        if (nn->b1) free(nn->b1);
        if (nn->W2) free(nn->W2);
        if (nn->b2) free(nn->b2);
        free(nn);
    }
}