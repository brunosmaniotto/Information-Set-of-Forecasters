"""Recursive, real-time evaluation of survey-expectation forecasts.

Every forecast for quarter t uses only data that were available in quarter t:
features as dated, and values of the target that had been realized by then.
Models are compared within information sets, so that a model with access to
the target's own past is only ever compared with other models that have it.
"""
