"""Task 3: bidirectional object-name <-> barcode-value lookup.

Pure bookkeeping over the detections/decodes produced by the rest of the
pipeline -- builds a catalog once per image (or across images) and answers
lookups in either direction, per the assignment's examples: a name maps to
a barcode value, a barcode value maps back to a name.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Catalog:
    # object label -> list of barcode values (supports multiple instances
    # of the same label, e.g. two boxes in one image)
    label_to_values: dict[str, list[str]] = field(default_factory=dict)
    value_to_label: dict[str, str] = field(default_factory=dict)

    def add(self, label: str, barcode_value: str) -> None:
        self.label_to_values.setdefault(label, []).append(barcode_value)
        self.value_to_label[barcode_value] = label

    def lookup(self, query: str) -> list[str]:
        """Return barcode value(s) if ``query`` matches an object label,
        or the object label if ``query`` matches a barcode value. Empty
        list if nothing matches either direction."""
        if query in self.label_to_values:
            return list(self.label_to_values[query])
        if query in self.value_to_label:
            return [self.value_to_label[query]]
        query_lower = query.lower()
        for label, values in self.label_to_values.items():
            if label.lower() == query_lower:
                return list(values)
        return []
