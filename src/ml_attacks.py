"""ML attack models for PUF CRP prediction."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def _build_mlp(input_dim, config):
    """Build a Keras MLP model."""
    from tensorflow import keras
    cfg = config["attacks"].get("mlp", {})
    layers = cfg.get("hidden_layers", [64, 64, 32])
    lr = cfg.get("learning_rate", 0.001)

    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(input_dim,)))
    for units in layers:
        model.add(keras.layers.Dense(units, activation="relu"))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model(name, config, input_dim=None):
    """Instantiate an ML model by name."""
    cfg_atk = config.get("attacks", {})

    if name == "lr":
        return LogisticRegression(max_iter=1000, solver="lbfgs")
    elif name == "svm":
        svm_cfg = cfg_atk.get("svm", {})
        return SVC(kernel=svm_cfg.get("kernel", "rbf"),
                    C=svm_cfg.get("C", 10.0))
    elif name == "dt":
        return DecisionTreeClassifier()
    elif name == "rf":
        rf_cfg = cfg_atk.get("rf", {})
        return RandomForestClassifier(
            n_estimators=rf_cfg.get("n_estimators", 100),
            max_depth=rf_cfg.get("max_depth"),
        )
    elif name == "knn":
        knn_cfg = cfg_atk.get("knn", {})
        return KNeighborsClassifier(n_neighbors=knn_cfg.get("n_neighbors", 5))
    elif name == "mlp":
        return _build_mlp(input_dim, config)
    elif name == "gbm":
        return GradientBoostingClassifier(n_estimators=100)
    elif name == "adaboost":
        return AdaBoostClassifier(n_estimators=100, algorithm="SAMME")
    else:
        raise ValueError(f"Unknown model: {name}")


def run_attack(model_name, X_train, y_train, X_test, y_test, config):
    """Train and evaluate a single ML attack model.

    Returns:
        dict with 'model_name', 'accuracy', 'predictions'.
    """
    input_dim = X_train.shape[1]
    model = get_model(model_name, config, input_dim)

    if model_name == "mlp":
        cfg_mlp = config["attacks"].get("mlp", {})
        model.fit(
            X_train, y_train,
            epochs=cfg_mlp.get("epochs", 50),
            batch_size=cfg_mlp.get("batch_size", 256),
            validation_split=0.1,
            verbose=0,
        )
        preds = (model.predict(X_test, verbose=0).flatten() >= 0.5).astype(int)
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

    accuracy = np.mean(preds == y_test)
    return {"model_name": model_name, "accuracy": accuracy, "predictions": preds}


def run_all_attacks(challenges, responses, config):
    """Run all configured ML attacks.

    Returns:
        List of result dicts, one per (dataset_size, model) combination.
    """
    train_ratio = config["dataset"].get("train_ratio", 0.8)
    model_names = config["attacks"]["models"]
    seed = config.get("seed", 42)

    scaler = StandardScaler()
    X_train, X_test, y_train, y_test = train_test_split(
        challenges.astype(np.float64), responses,
        train_size=train_ratio, random_state=seed,
    )
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    results = []
    for name in model_names:
        res = run_attack(name, X_train, y_train, X_test, y_test, config)
        results.append(res)
    return results
