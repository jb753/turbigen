"""Allow catching of clustering errors specifically."""


class ClusteringException(Exception):
    """No distribution of points meets the spacings asked for."""
