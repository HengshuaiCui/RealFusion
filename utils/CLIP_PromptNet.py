import torch
import torch.nn as nn
import torch.nn.functional as F
from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from utils.segformer_head import SegFormerHead
_tokenizer = _Tokenizer()


#------------------------clip prompt-------------------------------#
class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.positional_embedding = clip_model.positional_embedding
        self.transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x

class PromptLearner(nn.Module):
    def __init__(self, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = 16
        ctx_init = ""
        dtype = torch.float32
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = 224
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init

        else:
            # random initialization
            # print("Initializing class-specific contexts")
            ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        # print(f'Initial context: "{prompt_prefix}"')
        # print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        # print(prompts)
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        if torch.cuda.is_available():
            tokenized_prompts = tokenized_prompts.to('cuda')  # 将张量移动到 GPU
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = "end"

    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            prompts = torch.cat([prefix, ctx, suffix], dim=1)
            if torch.cuda.is_available():
                prompts = prompts.to('cuda')  # 将张量移动到 GPU

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i_half1 = ctx[i : i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i : i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [
                        prefix_i,     # (1, 1, dim)
                        ctx_i_half1,  # (1, n_ctx//2, dim)
                        class_i,      # (1, name_len, dim)
                        ctx_i_half2,  # (1, n_ctx//2, dim)
                        suffix_i,     # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i = ctx[i : i + 1, :, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        class_i,   # (1, name_len, dim)
                        ctx_i,     # (1, n_ctx, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError
        # print(prompts)
        return prompts

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)


        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q, k, v):
        B, N, C = q.shape
        assert k.shape == v.shape
        B, M, C = k.shape
        q = self.q_proj(q).reshape(B, N, self.num_heads, C // self.num_heads)
        k = self.k_proj(k).reshape(B, M, self.num_heads, C // self.num_heads)
        v = self.v_proj(v).reshape(B, M, self.num_heads, C // self.num_heads)

        attn = torch.einsum('bnkc,bmkc->bknm', q, k) * self.scale

        attn = attn.softmax(dim=-1)

        x = torch.einsum('bknm,bmkc->bnkc', attn, v).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Vision_to_Text(nn.Module):
    def __init__(self, visual_dim = 2048, text_dim = 1024, output_dim = 256, dropout = 0.1, nhead = 4):
        super().__init__()
        # ---------------#
        self.visual_dim = visual_dim
        self.text_dim = text_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.nhead = nhead
        self.visual_proj = nn.Sequential(
            nn.LayerNorm(self.visual_dim),
            nn.Linear(self.visual_dim, self.output_dim),
            nn.LayerNorm(self.output_dim),
        )

        self.text_proj = nn.Sequential(
            nn.LayerNorm(self.text_dim),
            nn.Linear(self.text_dim, self.output_dim),
        )
        self.cross_attn = Attention(dim=self.output_dim, num_heads=self.nhead, proj_drop=self.dropout)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(self.output_dim),
            nn.Linear(self.output_dim, self.visual_dim)
        )
    def forward(self, text, visual):#6 1024 , 4 2048 7 7
        B, C, H, W = visual.shape
        visual_embeddings = visual.reshape(B, C, H * W).permute(0, 2, 1)
        text_embeddings = text.expand(B, -1, -1)#B K C
        visual_embeddings = self.visual_proj(visual_embeddings)
        text_embeddings = self.text_proj(text_embeddings)
        text_embeddings = text_embeddings + self.cross_attn(text_embeddings, visual_embeddings, visual_embeddings)
        text_embeddings = self.out_proj(text_embeddings)
        score_map = torch.einsum('bchw,bkc->bkhw', visual, text_embeddings)

        return score_map

class PromptNet(nn.Module):
    def __init__(self, model_clip, input_text, num_classes):
        super(PromptNet, self).__init__()
        self.num_classes = num_classes
        self.model_clip = model_clip.float()
        self.model_clip.eval()
        self.dtype = torch.float32

        self.decoder_ir = SegFormerHead(feature_strides=[4, 8, 16, 32], in_channels=[256, 512, 1024, 2048 + self.num_classes], embedding_dim=256, num_classes=self.num_classes)
        self.decoder_rgb = SegFormerHead(feature_strides=[4, 8, 16, 32], in_channels=[256, 512, 1024, 2048 + self.num_classes], embedding_dim=256, num_classes=self.num_classes)
        #---------------#
        self.vision_to_text_ir = Vision_to_Text(visual_dim = 2048, text_dim = 1024, output_dim = 256, dropout = 0.1, nhead = 4)
        self.vision_to_text_rgb = Vision_to_Text(visual_dim = 2048, text_dim = 1024, output_dim = 256, dropout = 0.1, nhead = 4)


        self.prompt_learner = PromptLearner(input_text, model_clip)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.text_encoder = TextEncoder(model_clip)
        self.logit_scale = model_clip.logit_scale

    def forward(self, input_ir, input_rgb):
        #-------ir and rgb feature extractor----------------#
        ir_fea, rgb_fea = self.get_img_feature(input_ir, input_rgb) #[0~4] [3] 2048 7 7
        ori_ir = list(ir_fea[0:4])
        ori_rgb = list(rgb_fea[0:4])
        # ------------ir and rgb prompt-------------------#
        prompts = self.prompt_learner()#6 77 512
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts)#6 1024
        #----------ir and text cross attention--------#
        ir_3 = ir_fea[3]
        rgb_3 = rgb_fea[3]
        score_map_ir = self.vision_to_text_ir(text_features, ir_3)
        score_map_rgb = self.vision_to_text_rgb(text_features, rgb_3)
        score_map = score_map_ir + score_map_rgb
        #------------segformer head--------------------------#

        ori_ir[3] = torch.cat([ori_ir[3], score_map], dim=1)#
        ori_rgb[3] = torch.cat([ori_rgb[3], score_map], dim=1)#

        ir_pred = self.decoder_ir([ori_ir[0], ori_ir[1], ori_ir[2], ori_ir[3]])
        rgb_pred = self.decoder_rgb([ori_rgb[0], ori_rgb[1], ori_rgb[2], ori_rgb[3]])

        ir_out = F.interpolate(ir_pred, size=[224,224], mode='bilinear', align_corners=False)
        rgb_out = F.interpolate(rgb_pred, size=[224,224], mode='bilinear', align_corners=False)
        return ir_out, rgb_out, text_features, ir_3, rgb_3

    @torch.no_grad()
    def get_img_feature(self, input_ir, input_rgb):
        ir_feats = self.model_clip.encode_image(input_ir.type(self.dtype))
        rgb_feats = self.model_clip.encode_image(input_rgb.type(self.dtype))
        return ir_feats, rgb_feats
