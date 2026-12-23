"""Observability of the /chat pipeline: Prometheus metrics, structured JSON logs and the anonymous interaction log.

Rule of the package: only numbers, codes and fixed labels leave the request. The question, the answer, the masked
text and the excerpts are never a metric label, a log field or a row of the interaction log (LGPD).
"""
