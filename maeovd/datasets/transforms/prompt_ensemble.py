"""Dataset transforms for class-preserving prompt ensembling."""
from __future__ import annotations

from collections.abc import Sequence

from mmyolo.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadTextEnsemble:
    """Keep every alias grouped under its original detector class.

    ``LoadText`` selects only the first alias from each class group.  This
    transform instead leaves a nested ``classes x aliases`` structure for
    :class:`PromptEnsembleYOLOWorldDetector`.  The number and order of detector
    classes therefore remain identical to the COCO annotation contract.
    """

    def __init__(self, prompt_formats: Sequence[str] = ('{}',)) -> None:
        if (not isinstance(prompt_formats, Sequence)
                or isinstance(prompt_formats, (str, bytes))
                or not prompt_formats):
            raise ValueError('prompt_formats must be a non-empty sequence')
        self.prompt_formats = tuple(str(value) for value in prompt_formats)
        if any('{}' not in value for value in self.prompt_formats):
            raise ValueError('every prompt format must contain {}')

    def __call__(self, results: dict) -> dict:
        if 'texts' not in results:
            raise ValueError('LoadTextEnsemble requires class-grouped texts')
        class_texts = results['texts']
        if (not isinstance(class_texts, Sequence)
                or isinstance(class_texts, (str, bytes))
                or not class_texts):
            raise ValueError('texts must contain at least one class group')

        ensembles: list[list[str]] = []
        for class_index, aliases in enumerate(class_texts):
            if (not isinstance(aliases, Sequence)
                    or isinstance(aliases, (str, bytes))
                    or not aliases):
                raise ValueError(
                    f'class {class_index} must contain at least one alias')
            prompts: list[str] = []
            for alias in aliases:
                if not isinstance(alias, str) or not alias.strip():
                    raise ValueError(
                        f'class {class_index} contains an invalid alias')
                for prompt_format in self.prompt_formats:
                    prompt = prompt_format.format(alias.strip())
                    if prompt not in prompts:
                        prompts.append(prompt)
            ensembles.append(prompts)

        results['texts'] = ensembles
        return results
