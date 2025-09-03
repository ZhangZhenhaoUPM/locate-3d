import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from models.student_probabilistic_bbox_head import ProbabilisticBBoxHead
from models.model_utils.bbox_utils import box_cxcyczwhd_to_xyzxyz_jit


class LearnedPosEmbeddings(nn.Module):
    def __init__(self, dim=3, num_pos_feats=288):
        super().__init__()
        self.position_embedding_head = nn.Sequential(
            nn.Conv1d(dim, num_pos_feats, kernel_size=1),
            nn.BatchNorm1d(num_pos_feats),
            nn.ReLU(),
            nn.Conv1d(num_pos_feats, num_pos_feats, kernel_size=1),
        )

    def forward(self, xyz, train_3d=False):
        xyz = xyz.transpose(1, 2).contiguous()
        position_embedding = self.position_embedding_head(xyz)
        return position_embedding.transpose(1, 2)


def drop_path(x, drop_prob: float = 0.0, training: bool = False, scale_by_keep: bool = True):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)


class Block(nn.Module):
    def __init__(self, d_model, n_heads, dim_feedforward, dropout, drop_path, is_self_attn):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.query_norm = nn.LayerNorm(d_model)
        self.keys_norm = nn.LayerNorm(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.is_self_attn = is_self_attn
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, queries, queries_pos_embed, keys, keys_pos_embed, mask):
        if self.is_self_attn:
            normed_queries = self.query_norm(queries)
            normed_keys = self.query_norm(keys)
        else:
            normed_queries = self.query_norm(queries)
            normed_keys = keys

        attn_out = self.attn(
            (normed_queries + queries_pos_embed).transpose(0, 1),
            (normed_keys + keys_pos_embed).transpose(0, 1),
            (normed_keys + keys_pos_embed).transpose(0, 1),
            key_padding_mask=mask,
            need_weights=False,
        )[0].transpose(0, 1)

        queries = queries + self.drop_path(self.dropout(attn_out))
        queries = queries + self.drop_path(self.ffn(self.ffn_norm(queries)))
        return queries


class TransformerModule(nn.Module):
    def __init__(self, d_model, n_heads, dim_feedforward, dropout, drop_path, use_checkpointing):
        super().__init__()
        self.query_self_attn = Block(d_model, n_heads, dim_feedforward, dropout, drop_path, True)
        self.query_ptc_feat_attn = Block(d_model, n_heads, dim_feedforward, dropout, drop_path, False)
        self.ptc_feat_query_attn = Block(d_model, n_heads, dim_feedforward, dropout, drop_path, False)

    def forward(self, query_feats, query_pos_embed, text_feats, text_pos_embed, ptc_feats, ptc_pos_embed, query_mask, ptc_mask):
        query_feats = torch.cat([query_feats, text_feats], dim=1)
        query_pos_embed = torch.cat([query_pos_embed, text_pos_embed], dim=1)

        query_feats = self.query_self_attn(query_feats, query_pos_embed, query_feats, query_pos_embed, query_mask)
        query_feats = self.query_ptc_feat_attn(query_feats, query_pos_embed, ptc_feats, ptc_pos_embed, ptc_mask)
        ptc_feats = self.ptc_feat_query_attn(ptc_feats, ptc_pos_embed, query_feats, query_pos_embed, query_mask)

        text_feats = query_feats[:, -text_feats.shape[1] :]
        query_feats = query_feats[:, : -text_feats.shape[1]]
        return query_feats, text_feats, ptc_feats


class MaskPredictionHead(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.mask_embed = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, query_feats, ptc_feats):
        query_feats = self.mask_embed(query_feats)
        return torch.einsum("bqc,bnc->bqn", query_feats, ptc_feats)


class TextAlignmentHead(nn.Module):
    def __init__(self, d_model, max_tokens):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(d_model, d_model, 1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Conv1d(d_model, d_model, 1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Conv1d(d_model, max_tokens, 1),
        )

    def forward(self, query_feats):
        scores = self.net(query_feats.permute(0, 2, 1))
        return scores.transpose(1, 2)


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

        assert text_encoder in ["clip", "clip-large", "mock"], "Unsupported text encoder"
        self.text_encoder_type = text_encoder
        self.max_tokens = 77
        if text_encoder == "mock":
            self.text_encoder = None
            self.tokenizer = None
            self.text_encoder_hidden_size = 512
            self.mock_token_embed = nn.Embedding(4096, self.text_encoder_hidden_size)
        else:
            # Lazy import
            from transformers import AutoTokenizer, CLIPTextModelWithProjection
            self.clip_model = "openai/clip-vit-large-patch14"
            self.tokenizer = AutoTokenizer.from_pretrained(self.clip_model)
            self.text_encoder = CLIPTextModelWithProjection.from_pretrained(self.clip_model)
            self.text_encoder_hidden_size = self.text_encoder.config.hidden_size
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
        if isinstance(query, (list, tuple)) and len(query) == 1:
            query = query[0]
        pointclouds = [encoded_scene]
        captions = [query]

        device = next(self.parameters()).device

        ptc_feats = pad_sequence([pcd["features"] for pcd in pointclouds], batch_first=True).to(device)
        ptc_xyz = pad_sequence([pcd["points"] for pcd in pointclouds], batch_first=True).to(device)
        ptc_mask, query_mask = None, None

        predictions_class = []
        predictions_mask = []
        predictions_box_params = []
        predictions_box_mean = []

        ptc_feats = self.ptc_feat_projector(ptc_feats)
        ptc_pos = self.pos_embed_3d(ptc_xyz)

        if self.text_encoder_type == "mock":
            tokens_batch = []
            for c in captions:
                toks = c.lower().split()[: self.max_tokens]
                ids = [hash(t) % 4096 for t in toks]
                tokens_batch.append(torch.tensor(ids, dtype=torch.long))
            max_len = max([len(t) for t in tokens_batch]) if tokens_batch else 1
            padded = torch.zeros((len(tokens_batch), max_len), dtype=torch.long, device=device)
            attn_mask = torch.ones((len(tokens_batch), max_len), dtype=torch.bool, device=device)
            for i, t in enumerate(tokens_batch):
                padded[i, : len(t)] = t.to(device)
                attn_mask[i, : len(t)] = False
            text_attention_mask = attn_mask
            text_feats = self.text_projector(self.mock_token_embed(padded))
        else:
            from transformers import AutoTokenizer  # ensure available
            tokenized = self.tokenizer.batch_encode_plus(
                captions,
                padding="longest",
                return_tensors="pt",
                max_length=self.max_tokens,
                truncation=True,
            ).to(device)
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
        if self.cfg["encoder"].get("mock", False):
            from models.student_mock_encoder import MockEncoder3D
            self.encoder = MockEncoder3D(
                out_feat_dim=self.cfg["decoder"]["input_feat_dim"],
                num_points=self.cfg["encoder"].get("mock_num_points", 512),
            )
        else:
            from models.encoder_3djepa import Encoder3DJEPA  # type: ignore
            self.encoder = Encoder3DJEPA(**self.cfg["encoder"]) 
        self.decoder = StudentLocate3DDecoder(**self.cfg["decoder"]) 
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
