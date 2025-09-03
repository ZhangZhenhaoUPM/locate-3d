import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, CLIPTextModelWithProjection

from models.encoder_3djepa import Encoder3DJEPA
from models.probabilistic_bbox_head import ProbabilisticBBoxHead
from models.locate_3d_decoder import (
    LearnedPosEmbeddings,
    TransformerModule,
    MaskPredictionHead,
    TextAlignmentHead,
)
from models.model_utils.bbox_utils import box_cxcyczwhd_to_xyzxyz_jit


class StudentLocate3DDecoder(nn.Module):
    def __init__(
        self,
        d_model,
        input_feat_dim,
        num_queries,
        num_decoder_layers,
        transformer_n_heads,
        transformer_dim_feedforward,
        transformer_dropout,
        transformer_max_drop_path,
        transformer_use_checkpointing,
        freeze_text_encoder,
        text_encoder,
    ):
        super().__init__()

        assert text_encoder in ["clip", "clip-large"], "Only CLIP models are supported"
        self.clip_model = "openai/clip-vit-large-patch14"
        self.tokenizer = AutoTokenizer.from_pretrained(self.clip_model)
        self.text_encoder = CLIPTextModelWithProjection.from_pretrained(self.clip_model)
        self.text_encoder_hidden_size = self.text_encoder.config.hidden_size
        self.max_tokens = 77

        if freeze_text_encoder:
            for p in self.text_encoder.parameters():
                p.requires_grad = False

        # Projectors
        self.text_projector = nn.Sequential(
            nn.Linear(self.text_encoder_hidden_size, d_model),
            nn.LayerNorm(d_model, eps=1e-12),
            nn.Dropout(0.1),
        )
        self.ptc_feat_projector = nn.Sequential(
            nn.Linear(input_feat_dim, d_model),
            nn.LayerNorm(d_model, eps=1e-12),
            nn.Dropout(0.1),
        )

        # Positional embeddings
        self.pos_embed_3d = LearnedPosEmbeddings(dim=3, num_pos_feats=d_model)

        # Queries
        self.query_feat = nn.Embedding(num_queries, d_model)
        self.query_pos = nn.Embedding(num_queries, d_model)

        # Decoder
        self.decoder = nn.ModuleList()
        drop_paths = [
            x.item() for x in torch.linspace(0, transformer_max_drop_path, num_decoder_layers)
        ]
        for i in range(num_decoder_layers):
            self.decoder.append(
                TransformerModule(
                    d_model,
                    transformer_n_heads,
                    transformer_dim_feedforward,
                    transformer_dropout,
                    drop_paths[i],
                    transformer_use_checkpointing,
                )
            )

        # Heads
        self.mask_prediction_heads = nn.ModuleList(
            [MaskPredictionHead(d_model) for _ in range(num_decoder_layers)]
        )
        self.text_alignment_head = nn.ModuleList(
            [TextAlignmentHead(d_model, max_tokens=self.max_tokens) for _ in range(num_decoder_layers)]
        )

        # Probabilistic bbox head
        self.bbox_head = ProbabilisticBBoxHead(d_model)

        # BN momentum init
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.momentum = 0.1

    def forward(self, encoded_scene, query):
        pointclouds = [encoded_scene]
        captions = [query]

        ptc_feats = pad_sequence([pcd["features"] for pcd in pointclouds], batch_first=True).cuda()
        ptc_xyz = pad_sequence([pcd["points"] for pcd in pointclouds], batch_first=True).cuda()
        ptc_mask, query_mask = None, None

        predictions_class = []
        predictions_mask = []
        predictions_box_params = []
        predictions_box_mean = []

        ptc_feats = self.ptc_feat_projector(ptc_feats)
        ptc_pos = self.pos_embed_3d(ptc_xyz)

        tokenized = self.tokenizer.batch_encode_plus(
            captions,
            padding="longest",
            return_tensors="pt",
            max_length=self.max_tokens,
            truncation=True,
        ).to(ptc_feats.device)
        text_attention_mask = tokenized.attention_mask.ne(1).bool()
        encoded_text = self.text_encoder(**tokenized)
        text_feats = self.text_projector(encoded_text.last_hidden_state)
        text_pos = torch.zeros_like(text_feats)

        bsz = len(text_feats)
        query_feats = self.query_feat.weight.unsqueeze(0).repeat(bsz, 1, 1)
        query_pos = self.query_pos.weight.unsqueeze(0).repeat(bsz, 1, 1)

        for i in range(len(self.decoder)):
            query_feats, text_feats, ptc_feats = self.decoder[i](
                query_feats,
                query_pos,
                text_feats,
                text_pos,
                ptc_feats,
                ptc_pos,
                query_mask,
                ptc_mask,
            )

            mask = self.mask_prediction_heads[i](query_feats, ptc_feats)
            text_alignment = self.text_alignment_head[i](query_feats)
            box_params = self.bbox_head(query_feats, ptc_feats, ptc_xyz, ptc_mask=ptc_mask)

            # Mean box in xyzxyz from mu_center, mu_dims for convenience
            mean_box_cxcyczwhd = torch.cat([box_params["mu_center"], box_params["mu_dims"]], dim=-1)
            mean_box_xyzxyz = box_cxcyczwhd_to_xyzxyz_jit(mean_box_cxcyczwhd)

            predictions_class.append(text_alignment)
            predictions_mask.append(mask)
            predictions_box_params.append(box_params)
            predictions_box_mean.append(mean_box_xyzxyz)

        out = {
            "text_attn_mask": text_attention_mask,
            "pred_logits": predictions_class[-1],
            "pred_masks": predictions_mask[-1],
            "pred_box_params": predictions_box_params[-1],
            "pred_boxes_mean": predictions_box_mean[-1],
            "aux_outputs": [
                {
                    "pred_logits": a,
                    "pred_masks": b,
                    "pred_box_params": c,
                    "pred_boxes_mean": d,
                }
                for a, b, c, d in zip(
                    predictions_class[:-1],
                    predictions_mask[:-1],
                    predictions_box_params[:-1],
                    predictions_box_mean[:-1],
                )
            ],
        }

        return out


class StudentLocate3D(nn.Module):
    """
    Student model for distillation from Locate3D.
    Keeps the 3D-JEPA encoder and a language-conditioned decoder, but adds a
    probabilistic bbox head to produce uncertainty over 3D box parameters.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder3DJEPA(**self.cfg["encoder"]).cuda()
        self.decoder = StudentLocate3DDecoder(**self.cfg["decoder"]).cuda()
        self.freeze_encoder = False

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            if self.freeze_encoder:
                self.encoder.eval()
                self.decoder.train()
            else:
                self.encoder.train()
                self.decoder.train()
        else:
            self.encoder.eval()
            self.decoder.eval()
        return self

    @torch.no_grad()
    def load_from_checkpoint(self, checkpoint_path: str):
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        return missing, unexpected

    def forward(self, featurized_scene_dict, query):
        encoded = self.encoder(featurized_scene_dict)
        return self.decoder(encoded, query)

