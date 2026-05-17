"""学習前のデータバリデーション

データセットのディレクトリ構造、クラスバランス、チャネル間の整合性をチェックし、
オプションで破損画像を検出する。TF 非依存（pathlib/os/logging のみ使用）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".gif"})


class Severity(Enum):
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"


@dataclass(frozen=True)
class ValidationIssue:
    severity: Severity
    message: str
    channel: str = ""


@dataclass
class ChannelStats:
    channel: str
    path: str | Path
    class_names: list[str]
    class_counts: dict[str, int]
    total_images: int
    corrupt_images: int = 0


@dataclass
class ValidationResult:
    issues: list[ValidationIssue] = field(default_factory=list)
    channel_stats: list[ChannelStats] = field(default_factory=list)

    @property
    def has_critical(self) -> bool:
        return any(i.severity == Severity.CRITICAL for i in self.issues)

    @property
    def has_warning(self) -> bool:
        return any(i.severity == Severity.WARNING for i in self.issues)

    def summary(self) -> str:
        lines = ["Data validation summary:"]
        for s in self.channel_stats:
            lines.append(f"  [{s.channel}] {s.total_images} images, {len(s.class_names)} classes")
        critical_count = sum(1 for i in self.issues if i.severity == Severity.CRITICAL)
        warning_count = sum(1 for i in self.issues if i.severity == Severity.WARNING)
        lines.append(f"  Issues: {critical_count} CRITICAL, {warning_count} WARNING")
        return "\n".join(lines)


def validate_channel_directory(channel: str, path: Path) -> tuple[ChannelStats | None, list[ValidationIssue]]:
    issues: list[ValidationIssue] = []

    if not path.is_dir():
        issues.append(
            ValidationIssue(
                Severity.CRITICAL,
                f"Channel '{channel}' directory not found: {path}",
                channel,
            )
        )
        return None, issues

    subdirs = sorted([d for d in path.iterdir() if d.is_dir()])
    if not subdirs:
        issues.append(
            ValidationIssue(
                Severity.CRITICAL,
                f"Channel '{channel}' has no class subdirectories: {path}",
                channel,
            )
        )
        return None, issues

    class_names = [d.name for d in subdirs]
    class_counts: dict[str, int] = {}
    total = 0
    for d in subdirs:
        count = sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
        class_counts[d.name] = count
        total += count

    if total == 0:
        issues.append(
            ValidationIssue(
                Severity.CRITICAL,
                f"Channel '{channel}' has 0 images across all classes: {path}",
                channel,
            )
        )
        return None, issues

    stats = ChannelStats(
        channel=channel,
        path=str(path),
        class_names=class_names,
        class_counts=class_counts,
        total_images=total,
    )
    return stats, issues


def validate_class_balance(stats: ChannelStats, batch_size: int) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    counts = list(stats.class_counts.values())

    if not counts:
        return issues

    max_count = max(counts)
    min_count = min(counts)

    if min_count > 0 and max_count / min_count > 10:
        issues.append(
            ValidationIssue(
                Severity.WARNING,
                f"Channel '{stats.channel}' class imbalance: max/min ratio = {max_count / min_count:.1f} (> 10)",
                stats.channel,
            )
        )

    small_classes = [name for name, count in stats.class_counts.items() if count < batch_size]
    if small_classes:
        issues.append(
            ValidationIssue(
                Severity.WARNING,
                f"Channel '{stats.channel}' has classes with fewer samples "
                f"than batch_size ({batch_size}): {small_classes}",
                stats.channel,
            )
        )

    return issues


def validate_channel_consistency(
    channel_stats: list[ChannelStats],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    if len(channel_stats) <= 1:
        return issues

    train_stats = next((s for s in channel_stats if s.channel == "train"), None)
    if train_stats is None:
        return issues

    train_classes = set(train_stats.class_names)

    for s in channel_stats:
        if s.channel == "train":
            continue
        other_classes = set(s.class_names)
        if train_classes != other_classes:
            missing_in_other = train_classes - other_classes
            extra_in_other = other_classes - train_classes
            parts = []
            if missing_in_other:
                parts.append(f"missing in {s.channel}: {sorted(missing_in_other)}")
            if extra_in_other:
                parts.append(f"extra in {s.channel}: {sorted(extra_in_other)}")
            issues.append(
                ValidationIssue(
                    Severity.CRITICAL,
                    f"Class mismatch between 'train' and '{s.channel}': " + "; ".join(parts),
                    s.channel,
                )
            )

    return issues


def check_corrupt_images(channel: str, path: Path, class_names: list[str]) -> list[ValidationIssue]:
    try:
        from PIL import Image
    except ImportError:
        logger.debug("PIL not installed, skipping corrupt image check")
        return []

    issues: list[ValidationIssue] = []

    for class_name in class_names:
        class_dir = path / class_name
        if not class_dir.is_dir():
            continue
        for f in class_dir.iterdir():
            if not f.is_file() or f.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(f) as img:
                    img.verify()
            except Exception:
                issues.append(
                    ValidationIssue(
                        Severity.WARNING,
                        f"Corrupt image in '{channel}/{class_name}': {f.name}",
                        channel,
                    )
                )

    return issues


def validate_data(
    channels: dict[str, Path],
    batch_size: int = 32,
    check_images: bool = True,
) -> ValidationResult:
    all_issues: list[ValidationIssue] = []
    all_stats: list[ChannelStats] = []

    for channel, path in channels.items():
        stats, issues = validate_channel_directory(channel, path)
        all_issues.extend(issues)
        if stats is not None:
            all_stats.append(stats)
            all_issues.extend(validate_class_balance(stats, batch_size))
            if check_images:
                all_issues.extend(check_corrupt_images(channel, Path(stats.path), stats.class_names))

    all_issues.extend(validate_channel_consistency(all_stats))

    return ValidationResult(issues=all_issues, channel_stats=all_stats)
