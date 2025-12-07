"""BCHNet variant that decodes with dense affinity instead of 4D convolution."""

from functools import reduce
from operator import add

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import resnet

from model.base.feature import extract_feat_res
from model.base.frequency_filter import Frequency_filter
from dense_affinity import DAMatComparison
from gl import GLModule, ContrastiveConfig


class BCHNetworkDenseAffinity(nn.Module):
    r"""Backbone + dense-affinity decoder.

    The feature extractor & optional QSM/FDF modules are shared with BCHNet,
    while the decoder replaces the 4D convolution head with the DAM module.
    """

    def __init__(self, backbone='resnet50', use_qsm=True, use_fdf=True, use_bhc=False,
                 use_gl=False, gl_config=None):
        super().__init__()

        self.backbone_type = backbone
        self.use_qsm = use_qsm
        self.use_fdf = use_fdf
        self.use_gl = use_gl

        if backbone != 'resnet50':
            raise ValueError('BCHNetworkDenseAffinity currently supports resnet50 only')

        self.backbone = resnet.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
        self.feat_ids = list(range(4, 17))
        self.extract_feats = extract_feat_res
        nbottlenecks = [3, 4, 6, 3]

        self.bottleneck_ids = reduce(add, list(map(lambda x: list(range(x)), nbottlenecks)))
        self.lids = reduce(add, [[i + 1] * x for i, x in enumerate(nbottlenecks)])
        self.stack_ids = torch.tensor(self.lids).bincount().__reversed__().cumsum(dim=0)[:3]
        self.backbone.eval()
        self.cross_entropy_loss = nn.CrossEntropyLoss()

        self.FDF = Frequency_filter(shape=(1, 2048, 13, 13))
        self.dam_decoder = DAMatComparison()
        num_layers = len(self.feat_ids) - 3
        self.affinity_head = nn.Sequential(
            nn.Conv2d(num_layers, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1)
        )
        if self.use_gl:
            if gl_config is None:
                gl_config = ContrastiveConfig()

            class BackboneWrapper(nn.Module):
                def __init__(self, outer):
                    super().__init__()
                    self.outer = outer

                def extract_feats(self, img):
                    return self.outer.extract_feats(img, self.outer.backbone, self.outer.feat_ids,
                                                    self.outer.bottleneck_ids, self.outer.lids)

            backbone_wrapper = BackboneWrapper(self)
            class_ids = [0]
            self.gl_module = GLModule(backbone_wrapper, class_ids, config=gl_config)
        else:
            self.gl_module = None

    def forward(self, query_img, support_img, support_mask):
        query_feats = self.extract_feats(query_img, self.backbone, self.feat_ids,
                                         self.bottleneck_ids, self.lids)
        support_feats = self.extract_feats(support_img, self.backbone, self.feat_ids,
                                           self.bottleneck_ids, self.lids)

        if self.gl_module is not None:
            query_feats, support_feats = self.task_adapt_with_gl(query_feats, support_feats,
                                                                 query_img, support_img, support_mask)
        fg_support_feats, prototypes_f, prototypes_b = self.mask_feature(support_feats, support_mask.clone())

        if self.use_qsm:
            sim_mat = self.similarity(query_feats, prototypes_f, prototypes_b)
            P_f1, P_b2 = self.SSP_func(query_feats, sim_mat)
            M_self = self.self_similarity(query_feats, P_f1)
            Pf_self = self.masked_average_pooling(query_feats, M_self)
            mask_rough = self.query_similarity_func(query_feats, Pf_self, P_b2)
            M_rough = []
            for mask_f in mask_rough:
                mask_b = 1 - mask_f
                cat_mask = torch.cat((mask_b.unsqueeze(1), mask_f.unsqueeze(1)), dim=1)
                M_rough.append(cat_mask)
            fg_query_feats = self.mask_query_feature(query_feats, mask_rough)
        else:
            M_rough = []
            fg_query_feats = []
            for feature in query_feats:
                fg_mask = torch.ones(feature.size(0), feature.size(2), feature.size(3),
                                     device=feature.device, dtype=feature.dtype)
                bg_mask = torch.zeros_like(fg_mask)
                M_rough.append(torch.stack((bg_mask, fg_mask), dim=1))
                fg_query_feats.append(feature)

        query_feats = self.filter(query_feats)
        fg_support_feats = self.filter(fg_support_feats)
        support_feats = self.filter(support_feats)
        fg_query_feats = self.filter(fg_query_feats)

        logit_map = self.decode_with_dense_affinity(query_feats, fg_support_feats, support_mask)
        logit_map = F.interpolate(logit_map.unsqueeze(1), size=query_img.size()[2:], mode='bilinear', align_corners=True).squeeze(1)
        logits = torch.stack((-logit_map, logit_map), dim=1)

        return logits, None, M_rough

    # --- helper functions (identical to BCHNet) ---
    def mask_feature(self, features, support_mask):
        eps = 1e-6
        prototypes_f, prototypes_b, fg_features = [], [], []
        for feature in features:
            mask = F.interpolate(support_mask.unsqueeze(1).float(), feature.size()[2:],
                                 mode='bilinear', align_corners=True)
            bg_mask = 1 - mask
            feature_f = feature * mask
            feature_b = feature * bg_mask
            proto_f = feature_f.sum((2, 3)) / (mask.sum((2, 3)) + eps)
            proto_b = feature_b.sum((2, 3)) / (bg_mask.sum((2, 3)) + eps)
            prototypes_f.append(proto_f)
            prototypes_b.append(proto_b)
            fg_features.append(feature_f)
        return fg_features, prototypes_f, prototypes_b

    def similarity(self, features, fg_proto, bg_proto):
        out = []
        for idx, feature in enumerate(features):
            similarity_fg = F.cosine_similarity(feature, fg_proto[idx].unsqueeze(2).unsqueeze(3), dim=1)
            similarity_bg = F.cosine_similarity(feature, bg_proto[idx].unsqueeze(2).unsqueeze(3), dim=1)
            out_cat = torch.cat((similarity_bg[:, None, ...], similarity_fg[:, None, ...]), dim=1) * 10.0
            out.append(out_cat)
        return out

    def SSP_func(self, features, sim_mat):
        Pq_f, Pq_sspb = [], []
        for i, feature_q in enumerate(features):
            bs = feature_q.shape[0]
            ch = feature_q.shape[1]
            pred_1 = sim_mat[i].softmax(1).view(bs, 2, -1)
            pred_fg = pred_1[:, 1]
            pred_bg = pred_1[:, 0]
            fg_ls, bg_local_ls = [], []
            for epi in range(bs):
                fg_thres, bg_thres = 0.7, 0.6
                cur_feat = feature_q[epi].view(ch, -1)
                if i <= 3:
                    k = 12
                elif i <= 9:
                    k = 6
                else:
                    k = 3
                if (pred_fg[epi] > fg_thres).sum() > 0:
                    fg_feat = cur_feat[:, (pred_fg[epi] > fg_thres)]
                else:
                    fg_feat = cur_feat[:, torch.topk(pred_fg[epi], k).indices]
                if (pred_bg[epi] > bg_thres).sum() > 0:
                    bg_feat = cur_feat[:, (pred_bg[epi] > bg_thres)]
                else:
                    bg_feat = cur_feat[:, torch.topk(pred_bg[epi], k).indices]
                fg_proto = fg_feat.mean(-1)
                fg_ls.append(fg_proto.unsqueeze(0))
                bg_feat_norm = bg_feat / torch.norm(bg_feat, 2, 0, True)
                cur_feat_norm = cur_feat / torch.norm(cur_feat, 2, 0, True)
                bg_sim = torch.matmul(cur_feat_norm.t(), bg_feat_norm) * 2.0
                bg_sim = bg_sim.softmax(-1)
                bg_proto_local = torch.matmul(bg_sim, bg_feat.t())
                bg_proto_local = bg_proto_local.t().view(ch, *feature_q.shape[-2:]).unsqueeze(0)
                bg_local_ls.append(bg_proto_local)
            Pq_f.append(torch.cat(fg_ls, 0).unsqueeze(-1).unsqueeze(-1))
            Pq_sspb.append(torch.cat(bg_local_ls, 0))
        return Pq_f, Pq_sspb

    def self_similarity(self, features, fg_proto):
        M_self = []
        for feature_q, proto in zip(features, fg_proto):
            similarity_fg = F.cosine_similarity(feature_q, proto, dim=1)
            threshold = 0.6
            foreground_mask = (similarity_fg >= threshold).float()
            M_self_fg = foreground_mask
            M_self_bg = 1 - foreground_mask
            M_self.append(torch.cat((M_self_bg.unsqueeze(1), M_self_fg.unsqueeze(1)), dim=1))
        return M_self

    def masked_average_pooling(self, features, masks):
        eps = 1e-6
        out = []
        for feature, mask in zip(features, masks):
            pred_mask = mask.argmax(dim=1).unsqueeze(1).float()
            fg_feature = feature * pred_mask
            proto_f = fg_feature.sum((2, 3)) / (pred_mask.sum((2, 3)) + eps)
            out.append(proto_f.unsqueeze(-1).unsqueeze(-1))
        return out

    def query_similarity_func(self, features, fg_proto, bg_proto):
        out = []
        for idx, feature in enumerate(features):
            similarity_fg = F.cosine_similarity(feature, fg_proto[idx], dim=1)
            similarity_bg = F.cosine_similarity(feature, bg_proto[idx], dim=1)
            out_cat = torch.cat((similarity_bg.unsqueeze(1), similarity_fg.unsqueeze(1)), dim=1) * 10.0
            out.append(out_cat.argmax(dim=1))
        return out

    def mask_query_feature(self, features, rough_masks):
        fg_features = []
        for feature, mask in zip(features, rough_masks):
            fg_features.append(feature * mask.unsqueeze(1))
        return fg_features

    def filter(self, feats):
        apm_feats = []
        target_channel = getattr(self.FDF, 'channel', None)
        for idx, feature in enumerate(feats):
            can_filter = self.use_fdf and idx > 9 and target_channel is not None and feature.shape[1] == target_channel
            if idx <= 9 or not can_filter:
                apm_feats.append(feature)
            else:
                apm_feats.append(self.FDF(feature))
        return apm_feats

    def decode_with_dense_affinity(self, query_feats, support_feats, support_mask):
        stacked_support = [feat.unsqueeze(1) for feat in support_feats]
        stacked_mask = support_mask.unsqueeze(1)
        q_pred_stack = self.dam_decoder.calc_q_pred_coarses(query_feats, stacked_support, stacked_mask, l0=3)
        logit_mask = self.affinity_head(q_pred_stack).squeeze(1)
        return logit_mask

    def task_adapt_with_gl(self, query_feats, support_feats, query_img, support_img, support_mask):
        bsz = query_img.shape[0]
        s_img = support_img.unsqueeze(1)
        s_mask = support_mask.unsqueeze(1)
        # GLModule expects class ids; we use a dummy 0 since BCH is class-agnostic per episode
        q_feat_t, s_feat_t = self.gl_module.taskAdapt(query_img, s_img, s_mask, class_id=0)

        target_channel = getattr(self.FDF, 'channel', None)
        adapted_query = []
        for base, adapted in zip(query_feats, q_feat_t):
            if adapted is None or (target_channel is not None and base.shape[1] == target_channel):
                adapted_query.append(base)
            else:
                adapted_query.append(adapted.to(base.device))

        adapted_support = []
        for base, adapted in zip(support_feats, s_feat_t):
            if adapted is None or (target_channel is not None and base.shape[1] == target_channel):
                adapted_support.append(base)
            else:
                adapted_support.append(adapted.squeeze(1).to(base.device))

        return adapted_query, adapted_support

    # --- utility methods reused by training scripts ---
    def predict_mask_nshot(self, batch, nshot):
        logit_mask_agg = 0
        logit_mask_orig = []
        for s_idx in range(nshot):
            logit_mask, _, _ = self(batch['query_img'], batch['support_imgs'][:, s_idx],
                                    batch['support_masks'][:, s_idx])
            logit_mask_agg += logit_mask.argmax(dim=1)
            logit_mask_orig.append(logit_mask)
            if nshot == 1:
                return logit_mask_agg, logit_mask_orig, [logit_mask]
        bsz = logit_mask_agg.size(0)
        max_vote = logit_mask_agg.view(bsz, -1).max(dim=1)[0]
        max_vote = torch.stack([max_vote, torch.ones_like(max_vote).long()])
        max_vote = max_vote.max(dim=0)[0].view(bsz, 1, 1)
        pred_mask = (logit_mask_agg.float() / max_vote).clamp(0, 1)
        return pred_mask, logit_mask_orig, logit_mask_orig

    def final_predict(self, query_img, support_img, support_mask):
        query_feats = self.extract_feats(query_img, self.backbone, self.feat_ids,
                                         self.bottleneck_ids, self.lids)
        support_feats = self.extract_feats(support_img, self.backbone, self.feat_ids,
                                           self.bottleneck_ids, self.lids)
        query_feats = self.filter(query_feats)
        support_feats = self.filter(support_feats)
        logit_mask = self.decode_with_dense_affinity(query_feats, support_feats, support_mask)
        logit_mask = F.interpolate(logit_mask.unsqueeze(1), size=query_img.size()[2:], mode='bilinear', align_corners=True)
        return torch.cat((-logit_mask, logit_mask), dim=1)

    def compute_objective(self, logit_mask, gt_mask):
        bsz = logit_mask.size(0)
        logit_mask = logit_mask.view(bsz, 2, -1)
        gt_mask = gt_mask.view(bsz, -1).long()
        return self.cross_entropy_loss(logit_mask, gt_mask)

    def train_mode(self):
        self.train()
        self.backbone.eval()

    def pred_mask_loss(self, pred_mask, gt):
        loss = 0.0
        for mask in pred_mask:
            gt_mask = F.interpolate(gt.unsqueeze(1).float(), mask.size()[2:], mode='bilinear', align_corners=True)
            loss = loss + self.compute_objective(mask.float(), gt_mask)
        return loss / 13.0
