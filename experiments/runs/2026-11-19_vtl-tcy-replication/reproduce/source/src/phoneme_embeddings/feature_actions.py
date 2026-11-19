"""Symbolic feature operations for evaluation/controls, never predictor conditioning labels."""
import json


def apply_feature_action(labels,source,action):
    features=dict(labels[source]['features'])
    if action['feature'] not in features or features[action['feature']]!=action['from']:
        raise ValueError('Action is not defined on source features')
    features[action['feature']]=action['to']
    matches=[label for label,item in labels.items() if item['features']==features]
    if len(matches)!=1:raise ValueError('No unique observed intermediate class')
    return matches[0]
