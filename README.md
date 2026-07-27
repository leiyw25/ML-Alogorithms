# 机器学习辨识算法库

基于 C 语言实现的机器学习辨识算法库，包含逻辑回归、支持向量机、神经网络和 AdaBoost 四种分类算法。

## 目录结构

```
机器学习辨识算法/
├── model/              # 算法模块
│   ├── data_utils.c/.h        # 数据工具
│   ├── logistic_regression.c/.h  # 逻辑回归
│   ├── svm.c/.h               # 支持向量机
│   ├── ann.c/.h               # 神经网络
│   └── boosting_tree.c/.h     # AdaBoost提升树
├── test/               # 测试代码
│   ├── test_all.c      # 综合测试
│   ├── test_data.csv   # 测试数据集示例
│   └── Makefile        # 编译脚本
├── LICENSE
└── README.md
```

## 支持的算法

| 算法 | 核心特性 |
|------|----------|
| **逻辑回归** | L1/L2正则化、BGD/SGD/Mini-batch、早停 |
| **支持向量机** | Hinge损失、L2正则化、早停 |
| **神经网络** | Sigmoid/ReLU/Tanh、Xavier初始化、Mini-batch |
| **AdaBoost** | 决策树桩、直方图加速、早停 |

## 编译运行

```bash
# 编译
cd test && make

# 运行测试
./test_all.exe

# 清理
make clean
```

## API 示例

```c
// 逻辑回归
LogisticRegression* lr = create_model(n_features);
fit(lr, X, y, n_samples);
int pred = predict(lr, x);
free_model(lr);

// 支持向量机
SVM* svm = create_svm(n_features);
fit_svm(svm, X, y, n_samples);
free_svm(svm);

// 神经网络
NeuralNetwork* nn = create_nn(n_input, n_hidden, n_output);
fit_nn(nn, X, y, n_samples);
free_nn(nn);

// 提升树
BoostingTree* bt = create_boosting_tree(n_features, 100);
fit_boosting_tree(bt, X_mat, y, n_samples, NULL, NULL, 0);
free_boosting_tree(bt);
```

## 数据工具

```c
// 读取CSV
read_csv("data.csv", &X, &y, &n_samples, &n_features);

// 预处理
normalize_features(X, n_samples, n_features);
train_test_split(X, y, n_samples, 0.3, &X_train, &X_test, ...);

// 评估指标
accuracy_score(y_true, y_pred, n_samples);
f1_score(y_true, y_pred, n_samples);
```

## 注意事项

- 输入数据格式：`double** X`（特征），`int* y`（标签）
- Boosting Tree 使用 `DenseMatrix` 格式
- 编译时会出现宏重定义警告，不影响运行
- 交叉验证日志需手动创建 `log` 目录