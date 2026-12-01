"""Machine-readable candidate contract; the Agent owns planning and selection."""
from copy import deepcopy
from .candidates import MODEL_NAMES
from .metrics import DIRECTIONS


def capabilities(modality=None):
    if modality not in {None, "tabular", "text", "image"}:
        raise ValueError("unsupported modality")
    definitions = {
        "logistic_regression": (["tabular", "text"], "baseline", ["C", "max_iter", "solver", "class_weight", "feature_scaling", "svd_components"], "always"),
        "random_forest": (["tabular", "text"], "baseline", ["n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight", "n_jobs"], "always"),
        "linear_svm": (["tabular", "text"], "priority", ["C", "max_iter", "tol", "class_weight", "calibrate", "feature_scaling", "svd_components"], "when calibrated"),
        "rbf_svm": (["tabular", "text"], "priority", ["C", "gamma", "cache_size", "probability", "class_weight", "feature_scaling", "svd_components"], "when params.probability=true"),
        "complement_nb": (["tabular", "text"], "fast_backup", ["alpha", "fit_prior", "norm", "feature_scaling"], "always"),
        "mlp": (["tabular", "text"], "optional", ["hidden_layer_sizes", "alpha", "max_iter", "early_stopping", "n_iter_no_change", "batch_size", "solver", "learning_rate_init", "feature_scaling", "svd_components"], "always"),
        "gradient_boosting": (["tabular", "text"], "priority", ["n_estimators", "max_depth", "learning_rate", "min_samples_leaf", "subsample"], "always"),
        "catboost": (["tabular"], "priority", ["iterations", "depth", "learning_rate", "l2_leaf_reg", "thread_count", "max_ctr_complexity", "boosting_type", "random_strength"], "always"),
        "hist_gradient_boosting": (["tabular"], "priority", ["max_iter", "learning_rate", "max_leaf_nodes", "max_depth", "min_samples_leaf", "l2_regularization", "early_stopping", "n_iter_no_change", "class_weight"], "always"),
    }
    models = []
    for name in MODEL_NAMES:
        modalities, priority, parameters, probability = definitions[name]
        record = {"name": name, "modalities": modalities, "search_priority": priority,
            "planner_parameter_fields": parameters, "probabilities": probability,
            "requires_nonnegative_features": name == "complement_nb",
            "raw_native_tabular": name in {"catboost", "hist_gradient_boosting"},
            "optional_dependency": "catboost==1.2.8" if name == "catboost" else None}
        if record["raw_native_tabular"]:
            record["constraints"] = ["preprocessing=partb; encoding=native; explicit numeric_columns",
                "categorical positions are derived by D; do not apply generic scaling or SVD"]
            if name == "hist_gradient_boosting":
                record["constraints"].append("at most 255 categories per categorical column")
        elif name == "complement_nb":
            record["constraints"] = ["nonnegative inputs; no signed text difference, standard scaling or SVD"]
        else:
            record["constraints"] = ["fit preprocessing on training data only; retain its state for prediction"]
        if name == "rbf_svm": record["resource_note"] = "bound sample size, cache_size and timeout; compare with linear_svm"
        if name == "mlp": record["resource_note"] = "optional exploration; inspect convergence, memory and seed variability"
        models.append(record)
    models.append({"name": "frozen_vision", "modalities": ["image"], "search_priority": "priority",
        "details_command": "vision-capabilities", "policy_command": "vision-suggest",
        "constraints": ["raw B image inputs; pre-provision pinned weights; keep backbone frozen",
                        "D owns weight-specific transforms; do not apply B's 64px preprocessor first"]})
    models.append({"name": "tabular_ensemble", "modalities": ["tabular"],
        "planner_parameter_fields": ["members", "groups", "threshold", "fusion"], "probabilities": "always",
        "constraints": ["binary 0/1 labels only; preprocess_options must be empty",
            "members OR compact groups; deployment max_members applies after expansion; threshold fixed at 0.5",
            "candidate: algorithm (lightgbm/catboost/xgboost/extra_trees), encoding, params, rules",
            "rules.numeric_columns must explicitly list numeric columns; other fields remain categorical",
            "catboost encoding=catboost; lightgbm encoding=native/onehot; xgboost/extra_trees encoding=onehot",
            "Only available_algorithms and deployment allowed_seeds may be used; CPU threads bounded by deployment",
            "Optional rules: ordinal_maps, frequency_columns, crosses, selected_values, aggregates, sums, drop_columns",
            "groups: [{candidate, seeds:[allowed integers], weight:positive number}]; each group weight is divided across its seeds",
            "fusion optional: {method:equal/simplex/logistic, folds:3/5, strength:0.1}; learns only on aligned training OOF; same members used at inference",
            "Without fusion use supplied fixed weights; with fusion equal ignores supplied weights, simplex learns nonnegative weights, logistic fits logit Stacking",
            "target_columns: transformed categorical columns for train-only cross-fitted target encoding; smooth: nonnegative number",
            "specialist: {group_column:raw column, weight:0..1, min_rows:integer>=2, local_params:object}; global fallback for unseen groups",
            "ordinal_maps: {column:{category:number}}; crosses:[[column1,column2]]; frequency_columns:[column]; drop_columns:[column]",
            "selected_values: [{name,selector,columns:{selector_value:source_column},value_map:{category:number}}]",
            "aggregates: [{name,columns:[column],value_map:{category:number}}]; sums:[{name,columns:[numeric_column]}]"]})
    from .text_pair_pipeline import PARAMETERS
    models.append({"name": "deberta_pair", "modalities": ["text"], "search_priority": "optional",
        "planner_parameter_fields": PARAMETERS, "probabilities": "always", "optional_dependency": "requirements-deberta.txt",
        "primary_metrics": ["accuracy"], "requires_explicit_configuration": "deberta",
        "constraints": ["exactly two ordered raw text columns; binary label 1 means first text wins",
                        "preprocess_options must be empty; D owns the tokenizer",
                        "provision pinned small/base weights before running; GPU recommended for fine-tuning",
                        "A owns candidate selection and final export; no task identity lookup"]})
    return deepcopy({"schema_version": 1, "selection_owner": "A", "task_identity_lookup": False,
        "models": [m for m in models if modality is None or modality in m["modalities"]], "metrics": DIRECTIONS,
        "text_preprocessing": {"analyzer": ["word", "char", "word_char"], "combine": ["concat", "difference"],
            "joint_fields": ["max_features", "min_df", "lowercase", "char_weight", "style_features"],
            "joint_constraints": "word_char uses fixed word [1,2]/char [3,5]; difference requires two ordered columns"},
        "runtime_path_fields": "A supplies actual paths from deployment config; model-generated paths are not needed",
        "strategy_document": "ABC_HANDOFF.md"})
