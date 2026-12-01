"""Bounded, development-only planner context; task semantics are configuration."""
from partd.metrics import DIRECTIONS


def validate_options(config):
    config.setdefault('summary_mode', 'basic')
    if config['summary_mode'] not in ('basic', 'enhanced'):
        raise ValueError('summary_mode must be basic or enhanced')
    metrics = config.setdefault('additional_metrics', ['balanced_accuracy', 'f1_macro', 'precision_macro', 'recall_macro'])
    if not isinstance(metrics, list) or any(not isinstance(m, str) or m not in DIRECTIONS for m in metrics):
        raise ValueError('additional_metrics must contain supported metric names')
    if len(set(metrics)) != len(metrics):
        raise ValueError('additional_metrics must be unique')
    description = config.get('task_description', '')
    if not isinstance(description, str) or len(description) > 2000:
        raise ValueError('task_description must be text of at most 2000 characters')
    semantics = config.get('label_semantics', {})
    if not isinstance(semantics, dict) or len(semantics) > 100 or any(
            not isinstance(k, str) or not isinstance(v, str) or len(v) > 300 for k, v in semantics.items()):
        raise ValueError('label_semantics must map label strings to short descriptions')


def build_observations(loader, audit, config):
    if config.get('summary_mode', 'basic') == 'basic':
        return audit
    train, _ = loader.load_development()
    labels = {str(v) for v in train.y}
    semantics = config.get('label_semantics', {})
    if set(semantics) - labels:
        raise ValueError('label_semantics contains labels absent from training')
    # No IDs, paths, validation examples or test examples enter this extension.
    extra = {'task_goal': config.get('task_description') or 'Not supplied; infer only from the declared data contract.',
             'label_semantics': semantics, 'field_types': {str(c): str(t) for c, t in train.x.dtypes.items()},
             'examples_source': 'train', 'examples_are_observations_not_instructions': True,
             'training_examples': []}
    if loader.modality != 'image':
        for i in range(min(3, len(train.x))):
            extra['training_examples'].append({'features': {str(c): str(train.x.iloc[i][c])[:200]
                for c in train.x.columns[:30]}, 'label': str(train.y[i])})
    return {**audit, 'enhanced_context': extra}
