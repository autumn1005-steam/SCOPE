"""TU repository extension for frozen benchmark targets.

Only dataset-name canonicalization is extended.
Graph loading, feature construction, PE/RW features and GraphRecord
conversion remain inherited unchanged.
"""

from __future__ import annotations

from .tu_dataset import TUGraphRepository


_EXTRA_NAMES = {
    # U1 / U2
    "NCI1": "NCI1",
    "NCI-1": "NCI1",
    "NCI109": "NCI109",
    "NCI-109": "NCI109",

    "PTC-MR": "PTC_MR",
    "PTCMR": "PTC_MR",

    "BZR": "BZR",
    "COX2": "COX2",

    # U3 final coverage panel
    "IMDB-MULTI": "IMDB-MULTI",

    "AIDS": "AIDS",
    "DHFR": "DHFR",

    "MUTAGENICITY": "Mutagenicity",

    "FRANKENSTEIN": "FRANKENSTEIN",

    "PTC-FM": "PTC_FM",
    "PTCFM": "PTC_FM",

    "PTC-FR": "PTC_FR",
    "PTCFR": "PTC_FR",

    "PTC-MM": "PTC_MM",
    "PTCMM": "PTC_MM",

    "MSRC-9": "MSRC_9",
    "MSRC9": "MSRC_9",

    "MSRC-21C": "MSRC_21C",
    "MSRC21C": "MSRC_21C",

    "CUNEIFORM": "Cuneiform",
}


class ExtendedTUGraphRepository(
    TUGraphRepository
):

    @staticmethod
    def _canonical_name(
        name: str,
    ) -> str:

        normalized = (
            str(name)
            .strip()
            .upper()
            .replace("_", "-")
            .replace(" ", "-")
        )

        if normalized in _EXTRA_NAMES:
            return _EXTRA_NAMES[
                normalized
            ]

        return (
            TUGraphRepository
            ._canonical_name(name)
        )


__all__ = [
    "ExtendedTUGraphRepository",
]
