# Copyright (c) Tencent Inc. All rights reserved.
"""
MAE Pretrain Detector for YOLO-World.

This module implements YOLOWorldMAEPretrainDetector which is designed for MAE-based
backbone pretraining before detection fine-tuning.

Key features:
- Uses pretrained YOLO-World backbone weights as initialization
- Only trains backbone + MAE decoder during pretraining
- Freezes neck and bbox_head to focus on visual representation learning
- Saves backbone weights after pretraining for fine-tuning
"""
from typing import Dict, List, Optional, Tuple, Union
import random
import torch
import torch.nn as nn
from torch import Tensor
from mmdet.structures import OptSampleList, SampleList
from mmyolo.models.detectors import YOLODetector
from mmyolo.registry import MODELS

from ..utils.patch_mask_utils import (
    patchify,
    random_masking_2d,
    semantic_guided_masking_2d,
    semantic_guided_masking_2d_from_packed,
    _load_lvis_category_frequency_from_ann,
    make_masked_image,
    compute_mae_loss_on_masked_patches,
    apply_spark_mask,
)


@MODELS.register_module()
class YOLOWorldMAEPretrainDetector(YOLODetector):
    """
    MAE Pretrain Detector for backbone enhancement.

    This detector is designed for MAE-based pretraining of the YOLO-World backbone
    before detection fine-tuning. It:
    - Loads pretrained YOLO-World weights for the backbone (with text encoder frozen)
    - Trains only the visual backbone + MAE decoder during pretraining
    - Freezes neck and bbox_head to focus on visual representation learning
    - Outputs MAE reconstruction loss to enhance the backbone's visual features

    After pretraining, the backbone weights can be extracted and used for
    detection fine-tuning with the standard YOLOWorldDetector.
    """

    def __init__(
        self,
        *args,
        mm_neck: bool = False,
        num_train_classes: int = 80,
        num_test_classes: int = 80,
        mae_branch: Union[dict, None] = None,
        mae_decoder: Union[dict, None] = None,
        freeze_neck_and_head: bool = True,
        freeze_text_model: bool = True,
        **kwargs,
    ) -> None:
        self.mm_neck = mm_neck
        self.num_train_classes = num_train_classes
        self.num_test_classes = num_test_classes
        self.mae_branch_cfg = mae_branch
        self.mae_decoder_cfg = mae_decoder
        self.freeze_neck_and_head = freeze_neck_and_head
        self.freeze_text_model = freeze_text_model
        super().__init__(*args, **kwargs)

        # MAE decoder and branch config
        self.mae_decoder = None
        self.mae_mask_ratio = 0.75
        self.mae_lambda = 1.0  # Higher weight for pretraining
        self.mae_prob_branch = 1.0  # Always apply MAE branch
        self.mae_spark_style = True
        self.mae_patch_size = 16
        self.mae_strides = (8, 16, 32)
        self.use_semantic_masking = False
        self.semantic_mask_ratios = dict(
            rare=0.4, common=0.1, frequent=0.0, background=0.6)
        self.category_id_to_freq = None
        self.mae_multi_scale = False
        self.mae_spark_mask_tokens = None

        if self.mae_branch_cfg and self.mae_decoder_cfg:
            self.mae_decoder = MODELS.build(self.mae_decoder_cfg)
            if isinstance(self.mae_branch_cfg, dict):
                self.mae_mask_ratio = self.mae_branch_cfg.get('mask_ratio', 0.75)
                self.mae_lambda = self.mae_branch_cfg.get('lambda_mae', 1.0)
                self.mae_spark_style = self.mae_branch_cfg.get('spark_style', True)
                self.mae_patch_size = self.mae_branch_cfg.get('patch_size', 16)
                self.use_semantic_masking = self.mae_branch_cfg.get(
                    'use_semantic_masking', False)
                self.semantic_mask_ratios = self.mae_branch_cfg.get(
                    'semantic_mask_ratios', self.semantic_mask_ratios)
                category_freq_file = self.mae_branch_cfg.get('category_freq_file', None)
                self.category_id_to_freq = self.mae_branch_cfg.get(
                    'category_id_to_freq', None)
                if self.category_id_to_freq is None and category_freq_file:
                    self.category_id_to_freq = _load_lvis_category_frequency_from_ann(
                        category_freq_file)
                elif self.use_semantic_masking and self.category_id_to_freq is None:
                    self.category_id_to_freq = {}

                # SparK learnable mask tokens
                if self.mae_branch_cfg.get('spark_learnable_token', False):
                    if getattr(self.mae_decoder, 'multi_scale', False):
                        chs = [m.in_channels for m in self.mae_decoder.fuse_layers]
                    else:
                        chs = [self.mae_decoder_cfg.get('in_ch', 512)]
                    self.mae_spark_mask_tokens = nn.ParameterList([
                        nn.Parameter(torch.zeros(1, c, 1, 1)) for c in chs
                    ])
            self.mae_multi_scale = getattr(self.mae_decoder, 'multi_scale', False)

        # Freeze neck and head for MAE pretraining
        self._freeze_detection_components()

    def _freeze_detection_components(self) -> None:
        """Freeze neck and bbox_head for MAE-only pretraining."""
        if self.freeze_neck_and_head and self.with_neck:
            for param in self.neck.parameters():
                param.requires_grad = False
            self.neck.eval()

        if self.freeze_neck_and_head and hasattr(self, 'bbox_head'):
            for param in self.bbox_head.parameters():
                param.requires_grad = False
            self.bbox_head.eval()

        # Freeze text model if configured
        if self.freeze_text_model and hasattr(self.backbone, 'text_model'):
            if self.backbone.text_model is not None:
                for param in self.backbone.text_model.parameters():
                    param.requires_grad = False
                self.backbone.text_model.eval()

    def train(self, mode: bool = True) -> None:
        """Set train mode, preserving freezing of detection components."""
        super().train(mode)
        if mode:
            self._freeze_detection_components()

    def loss(
        self,
        batch_inputs: Tensor,
        batch_data_samples: SampleList,
    ) -> Union[dict, list]:
        """
        Calculate MAE pretraining loss.

        For MAE pretraining, we only compute the MAE reconstruction loss.
        The detection head and neck are frozen and not trained.
        """
        self.bbox_head.num_classes = self.num_train_classes

        # MAE loss computation
        if self.mae_decoder is not None:
            loss_mae = self._forward_mae_branch(
                batch_inputs, batch_data_samples=batch_data_samples)
            if loss_mae is not None:
                losses = {'loss_mae': loss_mae}
            else:
                losses = {'loss_mae': torch.tensor(0.0, device=batch_inputs.device)}
        else:
            losses = {'loss_mae': torch.tensor(0.0, device=batch_inputs.device)}

        return losses

    def _forward_mae_branch(
        self,
        batch_inputs: Tensor,
        batch_data_samples: Optional[SampleList] = None,
    ) -> Union[Tensor, None]:
        """
        MAE branch: masked image -> backbone -> decoder -> MSE on masked patches.

        This is the core MAE pretraining forward pass.
        """
        N, _, H, W = batch_inputs.shape

        if H % self.mae_patch_size != 0 or W % self.mae_patch_size != 0:
            return None

        H_p = H // self.mae_patch_size
        W_p = W // self.mae_patch_size
        device = batch_inputs.device

        # Generate mask
        use_semantic = self.use_semantic_masking and self.category_id_to_freq is not None
        if use_semantic and isinstance(batch_data_samples, (list, tuple)) and \
           len(batch_data_samples) == N and hasattr(batch_data_samples[0], 'gt_instances'):
            mask = semantic_guided_masking_2d(
                batch_inputs,
                self.mae_patch_size,
                batch_data_samples,
                self.category_id_to_freq,
                mask_ratio_rare=self.semantic_mask_ratios.get('rare', 0.4),
                mask_ratio_common=self.semantic_mask_ratios.get('common', 0.1),
                mask_ratio_frequent=self.semantic_mask_ratios.get('frequent', 0.0),
                mask_ratio_background=self.semantic_mask_ratios.get('background', 0.6),
                device=device,
            )
        elif use_semantic and isinstance(batch_data_samples, dict) and \
             'bboxes_labels' in batch_data_samples:
            bl = batch_data_samples['bboxes_labels']
            if bl.shape[0] > 0 and bl.shape[1] >= 6:
                mask = semantic_guided_masking_2d_from_packed(
                    batch_inputs,
                    self.mae_patch_size,
                    bl,
                    self.category_id_to_freq,
                    mask_ratio_rare=self.semantic_mask_ratios.get('rare', 0.4),
                    mask_ratio_common=self.semantic_mask_ratios.get('common', 0.1),
                    mask_ratio_frequent=self.semantic_mask_ratios.get('frequent', 0.0),
                    mask_ratio_background=self.semantic_mask_ratios.get('background', 0.6),
                    device=device,
                )
            else:
                mask = random_masking_2d(H_p, W_p, self.mae_mask_ratio, N, device)
        else:
            mask = random_masking_2d(H_p, W_p, self.mae_mask_ratio, N, device)

        # Create masked image
        masked_inputs = make_masked_image(batch_inputs, mask, self.mae_patch_size)

        # Get backbone features (only image backbone, no text needed)
        img_feats_mae = self.backbone.forward_image(masked_inputs)

        # Apply SparK-style masking on backbone features
        if self.mae_spark_style:
            mask_tokens = list(self.mae_spark_mask_tokens) if self.mae_spark_mask_tokens is not None else None
            img_feats_mae = apply_spark_mask(
                img_feats_mae, mask, mask_tokens=mask_tokens)

        # MAE decoder forward
        if self.mae_multi_scale:
            pred = self.mae_decoder(img_feats_mae)
        else:
            feat_p5 = img_feats_mae[-1]  # P5 features (stride 32)
            pred = self.mae_decoder(feat_p5)

        # Compute target and loss
        target = patchify(batch_inputs, self.mae_patch_size)
        loss_mae = compute_mae_loss_on_masked_patches(
            pred, target, mask, norm_pix=False)

        return self.mae_lambda * loss_mae

    def predict(
        self,
        batch_inputs: Tensor,
        batch_data_samples: SampleList,
        rescale: bool = True,
    ) -> SampleList:
        """Predict results - not used during pretraining."""
        img_feats, txt_feats = self.extract_feat(batch_inputs, batch_data_samples)
        self.bbox_head.num_classes = txt_feats[0].shape[0]
        results_list = self.bbox_head.predict(
            img_feats, txt_feats, batch_data_samples, rescale=rescale)
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def reparameterize(self, texts: List[List[str]]) -> None:
        """Encode text embeddings - not used during MAE pretraining."""
        self.texts = texts
        self.text_feats = self.backbone.forward_text(texts)
        self.reparameterized = True
        self.bbox_head.num_classes = self.num_test_classes

    def _forward(
        self,
        batch_inputs: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[List[Tensor]]:
        """Forward process - returns MAE features during pretraining."""
        img_feats = self.backbone.forward_image(batch_inputs)
        if self.with_neck and self.mm_neck:
            texts = getattr(batch_data_samples, 'texts', None) if batch_data_samples else None
            if texts is not None:
                txt_feats = self.backbone.forward_text(texts)
                img_feats = self.neck(img_feats, txt_feats)
        return img_feats

    def extract_feat(
        self,
        batch_inputs: Tensor,
        batch_data_samples: SampleList,
    ) -> Tuple[Tuple[Tensor], Tensor]:
        """Extract features - image only during MAE pretraining."""
        # During MAE pretraining, we only need image features
        img_feats = self.backbone.forward_image(batch_inputs)

        # Dummy text features to match interface
        N = batch_inputs.shape[0]
        dummy_txt_feats = torch.zeros(
            N, 1, 512, device=batch_inputs.device)  # type: ignore[assignment]

        if self.with_neck:
            img_feats = self.neck(img_feats)

        return img_feats, dummy_txt_feats

    def get_backbone_state_dict(self) -> Dict[str, Tensor]:
        """
        Get backbone state dict for saving after pretraining.

        Returns the state dict of only the backbone for use in fine-tuning.
        """
        backbone_state = {}
        backbone_prefix = 'backbone.'

        for key, value in self.state_dict().items():
            if key.startswith(backbone_prefix):
                new_key = key[len(backbone_prefix):]
                backbone_state[new_key] = value

        return backbone_state

    def load_backbone_from_checkpoint(
        self,
        checkpoint_path: str,
        strict: bool = False,
    ) -> None:
        """
        Load backbone weights from a checkpoint.

        Args:
            checkpoint_path: Path to the checkpoint file
            strict: Whether to strictly enforce that the keys match
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        # Filter to only backbone keys
        backbone_state = {}
        for key, value in state_dict.items():
            if key.startswith('backbone.'):
                backbone_state[key] = value

        self.backbone.load_state_dict(backbone_state, strict=strict)
        print(f"Loaded backbone weights from {checkpoint_path}")


@MODELS.register_module()
class YOLOWorldDetector(YOLODetector):
    """Implementation of YOLOW Series with optional MAE auxiliary branch."""

    def __init__(self,
                 *args,
                 mm_neck: bool = False,
                 num_train_classes=80,
                 num_test_classes=80,
                 mae_branch: Union[dict, None] = None,
                 mae_decoder: Union[dict, None] = None,
                 **kwargs) -> None:
        self.mm_neck = mm_neck
        self.num_train_classes = num_train_classes
        self.num_test_classes = num_test_classes
        self.mae_branch_cfg = mae_branch
        self.mae_decoder_cfg = mae_decoder
        super().__init__(*args, **kwargs)
        self.mae_decoder = None
        self.mae_mask_ratio = 0.75
        self.mae_lambda = 0.1
        self.mae_prob_branch = 1.0
        self.mae_spark_style = True
        self.mae_patch_size = 16
        self.mae_strides = (8, 16, 32)
        self.use_semantic_masking = False
        self.semantic_mask_ratios = dict(
            rare=0.4, common=0.1, frequent=0.0, background=0.6)
        self.category_id_to_freq = None
        self.mae_multi_scale = False
        self._mae_active = False
        self._mae_mask = None
        self._mae_target = None
        self.mae_spark_mask_tokens = None  # Optional learnable tokens per level
        if self.mae_branch_cfg and self.mae_decoder_cfg:
            self.mae_decoder = MODELS.build(self.mae_decoder_cfg)
            if isinstance(self.mae_branch_cfg, dict):
                self.mae_mask_ratio = self.mae_branch_cfg.get(
                    'mask_ratio', 0.75)
                self.mae_lambda = self.mae_branch_cfg.get('lambda_mae', 0.1)
                self.mae_prob_branch = self.mae_branch_cfg.get(
                    'prob_mae_branch', 1.0)
                self.mae_spark_style = self.mae_branch_cfg.get(
                    'spark_style', True)
                self.mae_patch_size = self.mae_branch_cfg.get(
                    'patch_size', 16)
                self.use_semantic_masking = self.mae_branch_cfg.get(
                    'use_semantic_masking', False)
                self.semantic_mask_ratios = self.mae_branch_cfg.get(
                    'semantic_mask_ratios', self.semantic_mask_ratios)
                category_freq_file = self.mae_branch_cfg.get(
                    'category_freq_file', None)
                self.category_id_to_freq = self.mae_branch_cfg.get(
                    'category_id_to_freq', None)
                if self.category_id_to_freq is None and category_freq_file:
                    self.category_id_to_freq = _load_lvis_category_frequency_from_ann(
                        category_freq_file)
                elif self.use_semantic_masking and self.category_id_to_freq is None:
                    self.category_id_to_freq = {}
                # SparK 可学习 mask token：feat = feat*(1-mask) + token*mask，减轻“空洞”分布偏移
                if self.mae_branch_cfg.get('spark_learnable_token', False):
                    if getattr(self.mae_decoder, 'multi_scale', False):
                        chs = [m.in_channels for m in self.mae_decoder.fuse_layers]
                    else:
                        chs = [self.mae_decoder_cfg.get('in_ch', 512)]
                    self.mae_spark_mask_tokens = nn.ParameterList([
                        nn.Parameter(torch.zeros(1, c, 1, 1)) for c in chs
                    ])
            self.mae_multi_scale = getattr(
                self.mae_decoder, 'multi_scale', False)

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
        self.bbox_head.num_classes = self.num_train_classes
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        losses = self.bbox_head.loss(img_feats, txt_feats, batch_data_samples)
        if self.mae_decoder is not None and self.training:
            if random.random() < self.mae_prob_branch:
                loss_mae = self._forward_mae_branch(
                    batch_inputs, batch_data_samples=batch_data_samples)
                if loss_mae is not None:
                    losses['loss_mae'] = self.mae_lambda * loss_mae
        return losses

    def _forward_mae_branch(
        self,
        batch_inputs: Tensor,
        batch_data_samples: Optional[SampleList] = None,
    ) -> Union[Tensor, None]:
        """MAE auxiliary branch: masked image -> backbone -> decoder -> MSE on masked patches."""
        N, _, H, W = batch_inputs.shape
        if H % self.mae_patch_size != 0 or W % self.mae_patch_size != 0:
            return None
        H_p = H // self.mae_patch_size
        W_p = W // self.mae_patch_size
        device = batch_inputs.device
        use_semantic = self.use_semantic_masking and self.category_id_to_freq is not None
        if use_semantic and isinstance(batch_data_samples, (list, tuple)) and len(batch_data_samples) == N and hasattr(batch_data_samples[0], 'gt_instances'):
            mask = semantic_guided_masking_2d(
                batch_inputs,
                self.mae_patch_size,
                batch_data_samples,
                self.category_id_to_freq,
                mask_ratio_rare=self.semantic_mask_ratios.get('rare', 0.4),
                mask_ratio_common=self.semantic_mask_ratios.get('common', 0.1),
                mask_ratio_frequent=self.semantic_mask_ratios.get('frequent', 0.0),
                mask_ratio_background=self.semantic_mask_ratios.get('background', 0.6),
                device=device,
            )
        elif use_semantic and isinstance(batch_data_samples, dict) and 'bboxes_labels' in batch_data_samples:
            bl = batch_data_samples['bboxes_labels']
            if bl.shape[0] > 0 and bl.shape[1] >= 6:
                mask = semantic_guided_masking_2d_from_packed(
                    batch_inputs,
                    self.mae_patch_size,
                    bl,
                    self.category_id_to_freq,
                    mask_ratio_rare=self.semantic_mask_ratios.get('rare', 0.4),
                    mask_ratio_common=self.semantic_mask_ratios.get('common', 0.1),
                    mask_ratio_frequent=self.semantic_mask_ratios.get('frequent', 0.0),
                    mask_ratio_background=self.semantic_mask_ratios.get('background', 0.6),
                    device=device,
                )
            else:
                mask = random_masking_2d(H_p, W_p, self.mae_mask_ratio, N, device)
        else:
            mask = random_masking_2d(
                H_p, W_p, self.mae_mask_ratio, N, device
            )
        masked_inputs = make_masked_image(
            batch_inputs, mask, self.mae_patch_size
        )
        img_feats_mae = self.backbone.forward_image(masked_inputs)
        if self.mae_spark_style:
            mask_tokens = list(self.mae_spark_mask_tokens) if self.mae_spark_mask_tokens is not None else None
            img_feats_mae = apply_spark_mask(
                img_feats_mae, mask, mask_tokens=mask_tokens
            )
        if self.mae_multi_scale:
            pred = self.mae_decoder(img_feats_mae)
        else:
            feat_p5 = img_feats_mae[-1]
            pred = self.mae_decoder(feat_p5)
        target = patchify(batch_inputs, self.mae_patch_size)
        loss_mae = compute_mae_loss_on_masked_patches(
            pred, target, mask, norm_pix=False
        )
        return loss_mae

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.
        """

        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)

        # self.bbox_head.num_classes = self.num_test_classes
        self.bbox_head.num_classes = txt_feats[0].shape[0]
        results_list = self.bbox_head.predict(img_feats,
                                              txt_feats,
                                              batch_data_samples,
                                              rescale=rescale)

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def reparameterize(self, texts: List[List[str]]) -> None:
        # encode text embeddings into the detector
        self.texts = texts
        self.text_feats = self.backbone.forward_text(texts)
        self.reparameterized = True
        self.bbox_head.num_classes = self.num_test_classes

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.
        """
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        results = self.bbox_head.forward(img_feats, txt_feats)
        return results

    def extract_feat(
            self, batch_inputs: Tensor,
            batch_data_samples: SampleList) -> Tuple[Tuple[Tensor], Tensor]:
        """Extract features."""
        txt_feats = None
        # If model has been reparameterized, use cached text features
        if getattr(self, 'reparameterized', False) and hasattr(self, 'text_feats'):
            txt_feats = self.text_feats
            img_feats = self.backbone.forward_image(batch_inputs)
        elif batch_data_samples is None:
            texts = self.texts
            txt_feats = self.text_feats
        elif isinstance(batch_data_samples,
                        dict) and 'texts' in batch_data_samples:
            texts = batch_data_samples['texts']
        elif isinstance(batch_data_samples, list) and hasattr(
                batch_data_samples[0], 'texts'):
            texts = [data_sample.texts for data_sample in batch_data_samples]
        elif hasattr(self, 'text_feats'):
            texts = self.texts
            txt_feats = self.text_feats
        else:
            raise TypeError('batch_data_samples should be dict or list.')
        if txt_feats is not None:
            # forward image only
            img_feats = self.backbone.forward_image(batch_inputs)
        else:
            img_feats, txt_feats = self.backbone(batch_inputs, texts)
        if self.with_neck:
            if self.mm_neck:
                img_feats = self.neck(img_feats, txt_feats)
            else:
                img_feats = self.neck(img_feats)
        return img_feats, txt_feats


@MODELS.register_module()
class SimpleYOLOWorldDetector(YOLODetector):
    """Implementation of YOLO World Series"""

    def __init__(self,
                 *args,
                 mm_neck: bool = False,
                 num_train_classes=80,
                 num_test_classes=80,
                 prompt_dim=512,
                 num_prompts=80,
                 embedding_path='',
                 reparameterized=False,
                 freeze_prompt=False,
                 use_mlp_adapter=False,
                 **kwargs) -> None:
        self.mm_neck = mm_neck
        self.num_training_classes = num_train_classes
        self.num_test_classes = num_test_classes
        self.prompt_dim = prompt_dim
        self.num_prompts = num_prompts
        self.reparameterized = reparameterized
        self.freeze_prompt = freeze_prompt
        self.use_mlp_adapter = use_mlp_adapter
        super().__init__(*args, **kwargs)

        if not self.reparameterized:
            if len(embedding_path) > 0:
                import numpy as np
                self.embeddings = torch.nn.Parameter(
                    torch.from_numpy(np.load(embedding_path)).float())
            else:
                # random init
                embeddings = nn.functional.normalize(torch.randn(
                    (num_prompts, prompt_dim)),
                                                     dim=-1)
                self.embeddings = nn.Parameter(embeddings)

            if self.freeze_prompt:
                self.embeddings.requires_grad = False
            else:
                self.embeddings.requires_grad = True

            if use_mlp_adapter:
                self.adapter = nn.Sequential(
                    nn.Linear(prompt_dim, prompt_dim * 2), nn.ReLU(True),
                    nn.Linear(prompt_dim * 2, prompt_dim))
            else:
                self.adapter = None

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
        self.bbox_head.num_classes = self.num_training_classes

        # Prepare MAE target if MAE branch is active
        if self._mae_active:
            from ..utils import patchify
            self._mae_target = patchify(batch_inputs, self.mae_patch_size)

        img_feats, txt_feats = self.extract_feat(batch_inputs, batch_data_samples)

        # Detection losses
        if self.reparameterized:
            losses = self.bbox_head.loss(img_feats, batch_data_samples)
        else:
            losses = self.bbox_head.loss(img_feats, txt_feats, batch_data_samples)

        # MAE branch loss
        if self._mae_active and self._mae_target is not None:
            # Get P5 features for MAE decoder (last feature map)
            mae_input_feat = img_feats[-1]  # P5 feature

            # MAE decoder forward
            mae_pred = self.mae_decoder(mae_input_feat)

            # Compute MAE loss using stored mask
            from ..utils import compute_mae_loss_on_masked_patches
            loss_mae = compute_mae_loss_on_masked_patches(mae_pred, self._mae_target, self._mae_mask)
            losses['loss_mae'] = self.mae_lambda * loss_mae

        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.
        """

        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)

        self.bbox_head.num_classes = self.num_test_classes
        if self.reparameterized:
            results_list = self.bbox_head.predict(img_feats,
                                                  self.text_feats,
                                                  batch_data_samples,
                                                  rescale=rescale)
        else:
            results_list = self.bbox_head.predict(img_feats,
                                                  txt_feats,
                                                  batch_data_samples,
                                                  rescale=rescale)

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.
        """
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        if self.reparameterized:
            results = self.bbox_head.forward(img_feats)
        else:
            results = self.bbox_head.forward(img_feats, txt_feats)
        return results

    def extract_feat(
            self, batch_inputs: Tensor,
            batch_data_samples: SampleList) -> Tuple[Tuple[Tensor], Tensor]:
        """Extract features."""
        # MAE branch logic
        mae_inputs = batch_inputs
        self._mae_active = False
        self._mae_mask = None

        if self.mae_decoder is not None and self.training:
            # Check if MAE branch should be triggered
            if random.random() < self.mae_prob_branch:
                self._mae_active = True
                # Generate masked inputs and mask
                from ..utils import random_masking_2d, make_masked_image
                H, W = batch_inputs.shape[-2:]
                num_patches_h = H // self.mae_patch_size
                num_patches_w = W // self.mae_patch_size
                self._mae_mask = random_masking_2d(
                    num_patches_h, num_patches_w, self.mae_mask_ratio,
                    batch_inputs.shape[0], batch_inputs.device
                )
                mae_inputs = make_masked_image(batch_inputs, self._mae_mask, self.mae_patch_size)

        # Extract features with optional MAE mask
        if self.mae_spark_style and self._mae_mask is not None:
            img_feats, _ = self.backbone(mae_inputs, None, mask=self._mae_mask, strides=self.mae_strides)
        else:
            img_feats, _ = self.backbone(mae_inputs, None)

        if not self.reparameterized:
            # use embeddings
            txt_feats = self.embeddings[None]
            if self.adapter is not None:
                txt_feats = self.adapter(txt_feats) + txt_feats
                txt_feats = nn.functional.normalize(txt_feats, dim=-1, p=2)
            txt_feats = txt_feats.repeat(img_feats[0].shape[0], 1, 1)
        else:
            txt_feats = None
        if self.with_neck:
            if self.mm_neck:
                img_feats = self.neck(img_feats, txt_feats)
            else:
                img_feats = self.neck(img_feats)
        return img_feats, txt_feats
