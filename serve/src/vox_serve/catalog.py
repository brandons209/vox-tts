"""The set of model bundles this server knows about, and voice resolution.

Pure logic over `manifest.ModelManifest`: no I/O beyond reading the bundles at
scan time, and no dependency on the web layer.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .backends.registry import REFERENCE_FREE
from .manifest import ManifestError, ModelManifest, VoiceSpec, load_manifest

log = logging.getLogger(__name__)

# Names stock OpenAI clients send. Home Assistant lets you type anything, but a
# plain `openai` SDK call defaults to one of these, so map them at the door.
DEFAULT_ALIASES: tuple[str, ...] = ("tts-1", "tts-1-hd", "gpt-4o-mini-tts")

QUALIFIER = "/"

# Cosmetic only, for the `/v1/models` entry an engine gets. An engine missing
# from here is listed under its own name.
ENGINE_DISPLAY: dict[str, str] = {"indextts": "IndexTTS", "openai": "OpenAI upstream"}


class CatalogError(ValueError):
    """A request named a model or voice the catalog cannot resolve."""

    def __init__(self, message: str, *, param: str, valid: list[str] | None = None) -> None:
        super().__init__(message)
        self.param = param
        self.valid = valid or []


@dataclass(frozen=True)
class Resolution:
    """A request resolved to a concrete bundle and reference set."""

    manifest: ModelManifest
    voice: VoiceSpec

    @property
    def qualified_voice(self) -> str:
        return f"{self.manifest.id}{QUALIFIER}{self.voice.name}"


@dataclass(frozen=True)
class Scope:
    """The bundles a request is allowed to resolve to.

    `model` names either one bundle or a whole engine, so the candidate set is a
    tuple rather than a manifest. `pinned` records that the caller named one
    exact bundle, which is what selects the stricter error messages: naming a
    bundle and being answered in another one's voice is worse than a 400.

    Ordered with the default model first when it is a member, so a voice several
    bundles share resolves to the default model.
    """

    name: str
    manifests: tuple[ModelManifest, ...]
    pinned: bool

    def __contains__(self, manifest: ModelManifest) -> bool:
        return any(m.id == manifest.id for m in self.manifests)

    @property
    def head(self) -> ModelManifest:
        return self.manifests[0]

    @property
    def voice_names(self) -> list[str]:
        """Bare names, deduplicated: a name two bundles share resolves to one."""
        return sorted({v for m in self.manifests for v in m.voices})

    @property
    def qualified_voices(self) -> list[str]:
        return sorted(f"{m.id}{QUALIFIER}{v}" for m in self.manifests for v in m.voices)

    @property
    def display_name(self) -> str:
        return f"{ENGINE_DISPLAY.get(self.name, self.name)} (any bundle)"


class Catalog:
    def __init__(
        self,
        models: dict[str, ModelManifest],
        *,
        default_model: str | None = None,
        default_voice: str | None = None,
        aliases: dict[str, str] | None = None,
    ) -> None:
        if not models:
            raise CatalogError("no model bundles found", param="model")
        self.models = models
        self.default_model = default_model or next(iter(models))
        if self.default_model not in models:
            # Engine names are resolvable as a request's `model`, but not here:
            # the service loads exactly this bundle at startup and compares
            # against its id on every admit, so it has to be a concrete one.
            engines = sorted({m.backend for m in models.values()})
            hint = " (an engine name is not a bundle)" if self.default_model in engines else ""
            raise CatalogError(
                f"default model {self.default_model!r} is not in the catalog{hint}",
                param="model",
                valid=sorted(models),
            )
        # An engine name is only reachable as a model because no bundle claims
        # it. Precedence keeps the bundle, so say so rather than leaving the
        # engine silently unnameable.
        for shadowed in sorted({m.backend for m in models.values()} & set(models)):
            log.warning(
                "bundle id %r is also an engine name; the bundle wins and the "
                "engine cannot be named as a model",
                shadowed,
            )
        self.default_voice = default_voice or None
        self.aliases = dict(aliases or {})
        # An alias is applied before a bundle id or an engine name, so one that
        # spells either makes that name unreachable as a model.
        backend_names = {m.backend for m in models.values()}
        for name in sorted(self.aliases):
            if name in backend_names:
                log.warning(
                    "alias %r is also an engine name; the alias wins and the "
                    "engine cannot be named as a model",
                    name,
                )
            elif name in models:
                log.warning(
                    "alias %r is also a bundle id; the alias wins and the bundle "
                    "cannot be named as a model",
                    name,
                )
        for name in DEFAULT_ALIASES:
            self.aliases.setdefault(name, self.default_model)

    @classmethod
    def scan(
        cls,
        models_dir: Path | str,
        *,
        default_model: str | None = None,
        default_voice: str | None = None,
        aliases: dict[str, str] | None = None,
        check_audio: bool = True,
        known_backends: frozenset[str] | None = None,
        reference_free: frozenset[str] = REFERENCE_FREE,
    ) -> Catalog:
        """Load every `*/model.yaml` under `models_dir`.

        A bundle that fails to parse is skipped with a warning rather than
        taking the whole service down; one bad bundle should not cost you the
        voices that do work.
        """
        models_dir = Path(models_dir)
        models: dict[str, ModelManifest] = {}
        for manifest_path in sorted(models_dir.glob("*/model.yaml")):
            try:
                manifest = load_manifest(
                    manifest_path.parent,
                    check_audio=check_audio,
                    known_backends=known_backends,
                    reference_free=reference_free,
                )
            except ManifestError as exc:
                log.warning("skipping bundle %s: %s", manifest_path.parent.name, exc)
                continue
            if manifest.id in models:
                log.warning(
                    "duplicate model id %r in %s; keeping the first",
                    manifest.id,
                    manifest_path.parent,
                )
                continue
            models[manifest.id] = manifest

        if not models:
            raise CatalogError(f"no usable model bundles under {models_dir}", param="model")
        return cls(
            models,
            default_model=default_model,
            default_voice=default_voice,
            aliases=aliases,
        )

    def backends(self) -> list[str]:
        """Engine names that are nameable as a model, in id order.

        Read off the bundles actually loaded rather than the backend registry,
        so an engine with nothing on disk is not offered.
        """
        return sorted({m.backend for m in self.models.values()})

    def scopes(self) -> list[Scope]:
        """One scope per engine, for `/v1/models` to advertise."""
        return [self.backend_scope(name) for name in self.backends()]

    def resolve(self, model: str | None = None, voice: str | None = None) -> Resolution:
        """Resolve an OpenAI-shaped (model, voice) pair to a bundle and voice.

        `model` names a scope rather than a bundle: one bundle when it is a
        bundle id or an alias for one, a whole engine when it is a backend name,
        and the entire catalog when it is absent. That is what lets a caller
        whose model setting is station-wide pin `indextts` once and switch
        character by voice alone.

        Voice lookup inside the scope is default-model-first, so a name two
        bundles of one character share resolves to the default model. Past that,
        exactly one in-scope bundle has to define the name; two is an error
        naming both rather than a guess.
        """
        scope = self.resolve_scope(model)

        if voice and QUALIFIER in voice:
            manifest, voice = self._split_qualified(voice, scope)
            if voice in manifest.voices:
                return Resolution(manifest, manifest.voice(voice))
            raise self._no_such_voice(manifest, voice)

        if not voice:
            head = scope.head
            voice = (
                self.default_voice
                if self.default_voice and self.default_voice in head.voices
                else head.default_voice
            )

        # The default model wins outright when it is in scope and has the name.
        default = self.models[self.default_model]
        if default in scope and voice in default.voices:
            return Resolution(default, default.voice(voice))

        matches = [m for m in scope.manifests if voice in m.voices]
        if len(matches) == 1:
            return Resolution(matches[0], matches[0].voice(voice))
        if len(matches) > 1:
            options = sorted(f"{m.id}{QUALIFIER}{voice}" for m in matches)
            raise CatalogError(
                f"voice {voice!r} is defined by more than one model; name it as one of {options}",
                param="voice",
                valid=options,
            )
        if scope.pinned:
            raise self._no_such_voice(scope.head, voice)
        raise CatalogError(
            f"unknown voice {voice!r}",
            param="voice",
            valid=scope.qualified_voices,
        )

    # -- scopes ------------------------------------------------------------

    def resolve_scope(self, model: str | None) -> Scope:
        """A model name to the bundles it allows.

        Precedence is alias, then bundle id, then engine name.
        """
        if not model:
            return Scope("", self._ordered(self.models.values()), pinned=False)
        resolved = self.aliases.get(model, model)
        if resolved in self.models:
            return Scope(resolved, (self.models[resolved],), pinned=True)
        if resolved in self.backends():
            return self.backend_scope(resolved)
        raise CatalogError(
            f"unknown model {model!r}",
            param="model",
            valid=sorted(self.models) + sorted(self.aliases) + self.backends(),
        )

    def backend_scope(self, backend: str) -> Scope:
        members = [m for m in self.models.values() if m.backend == backend]
        return Scope(backend, self._ordered(members), pinned=False)

    def _ordered(self, manifests: Iterable[ModelManifest]) -> tuple[ModelManifest, ...]:
        """Default model first, then the rest by id, so `head` is deterministic."""
        members = sorted(manifests, key=lambda m: m.id)
        default = self.models[self.default_model]
        rest = [m for m in members if m.id != default.id]
        if any(m.id == default.id for m in members):
            return (default, *rest)
        return tuple(rest)

    def _split_qualified(self, voice: str, scope: Scope) -> tuple[ModelManifest, str]:
        """`<model>/<voice>`, checked for membership of the scope.

        The qualifier names a bundle, never an engine: `indextts/pinkie` would
        be asking the same question the scope already answers.
        """
        model_part, _, voice_part = voice.partition(QUALIFIER)
        manifest = self.models.get(self.aliases.get(model_part, model_part))
        if manifest is None:
            raise CatalogError(
                f"unknown model {model_part!r} in voice {voice!r}",
                param="voice",
                valid=scope.qualified_voices,
            )
        if manifest not in scope:
            if scope.pinned:
                raise CatalogError(
                    f"voice {voice!r} belongs to model {manifest.id!r}, but model "
                    f"{scope.head.id!r} was requested",
                    param="voice",
                )
            raise CatalogError(
                f"voice {voice!r} belongs to model {manifest.id!r}, which {scope.name!r} "
                f"does not serve",
                param="voice",
                valid=scope.qualified_voices,
            )
        return manifest, voice_part

    @staticmethod
    def _no_such_voice(manifest: ModelManifest, voice: str) -> CatalogError:
        return CatalogError(
            f"model {manifest.id!r} has no voice {voice!r}",
            param="voice",
            valid=[f"{manifest.id}{QUALIFIER}{v}" for v in sorted(manifest.voices)],
        )
