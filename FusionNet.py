import torch
import torch.nn as nn

class BasicConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel, stride=1, activation=None, use_bn=False):
        super(BasicConv, self).__init__()
        self.use_bn = use_bn
        self.activation = activation
        self.conv = nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2)
        self.conv.weight.data.normal_(0, 0.01)
        self.conv.bias.data.zero_()
        self.bn = nn.BatchNorm2d(out_channels)
        self.bn.weight.data.fill_(1)
        self.bn.bias.data.zero_()

    def forward(self, input):
        input = self.conv(input)
        if self.use_bn:
            input = self.bn(input)
        if self.activation:
            input = self.activation(input)

        return input


class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        base_channel = 32
        self.avgpool = nn.AvgPool2d((2, 2))
        self.conv1_1_2 = BasicConv(1, base_channel, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv1_2_2 = BasicConv(base_channel, base_channel, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)

        self.conv2_1_2 = BasicConv(base_channel, base_channel * 2, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv2_2_2 = BasicConv(base_channel * 2, base_channel * 2, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)

        self.conv3_1_2 = BasicConv(base_channel * 2, base_channel * 4, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv3_2_2 = BasicConv(base_channel * 4, base_channel * 4, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv3_3_2 = BasicConv(base_channel * 4, base_channel * 4, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)


    def forward(self, x):
        x = self.conv1_1_2(x)
        x = self.conv1_2_2(x)
        s1 = x
        x = self.avgpool(x)
        x = self.conv2_1_2(x)
        x = self.conv2_2_2(x)
        s2 = x
        x = self.avgpool(x)
        x = self.conv3_1_2(x)
        x = self.conv3_2_2(x)
        x = self.conv3_3_2(x)
        s3 = x

        return s1, s2, s3

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        base_channel = 32
        self.maxpool = nn.MaxPool2d(2, 2)
        self.conv1_2 = BasicConv(base_channel * 4, base_channel * 2, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv2_2 = BasicConv(base_channel * 2, base_channel * 2, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.AT_1 = AffineTransform(base_channel * 2)

        self.conv3_2 = BasicConv(base_channel * 4, base_channel, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv4_2 = BasicConv(base_channel, base_channel, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.AT_2 = AffineTransform(base_channel)

        self.conv5_2 = BasicConv(base_channel * 2, base_channel, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.conv6_2 = BasicConv(base_channel, base_channel, 3, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        self.AT_3 = AffineTransform(base_channel)

        self.conv_out = BasicConv(base_channel, 1, 1, 1, activation=nn.Sigmoid(), use_bn=False)

    def forward(self, s1, s2, s3):
        at_list = []
        x = s3
        x = self.conv1_2(x)
        x = self.conv2_2(x)
        at_1 = self.AT_1(x)
        at_list.append(at_1)

        x = nn.functional.interpolate(at_1, scale_factor=2, mode='bilinear', align_corners=True)
        x = torch.cat([x, s2], 1)
        x = self.conv3_2(x)
        x = self.conv4_2(x)
        at_2 = self.AT_2(x)
        at_list.append(at_2)

        x = nn.functional.interpolate(at_2, scale_factor=2, mode='bilinear', align_corners=True)
        x = torch.cat([x, s1], 1)
        x = self.conv5_2(x)
        x = self.conv6_2(x)
        at_3 = self.AT_3(x)
        at_list.append(at_3)

        x = self.conv_out(x)
        return x, at_list


class FusionModule(nn.Module):
    def __init__(self, input_channel):
        super(FusionModule, self).__init__()
        self.input_channel = input_channel
        reduction = 4
        self.conv1 = nn.Sequential(
            BasicConv(self.input_channel, self.input_channel, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=True),
            BasicConv(self.input_channel, self.input_channel, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        )
        self.conv2 = nn.Sequential(
            BasicConv(self.input_channel, self.input_channel, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=True),
            BasicConv(self.input_channel, self.input_channel, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=True)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp_ir = nn.Sequential(
            nn.Linear(self.input_channel, self.input_channel // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(self.input_channel // reduction, self.input_channel)
        )
        self.mlp_rgb = nn.Sequential(
            nn.Linear(self.input_channel, self.input_channel // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(self.input_channel // reduction, self.input_channel)
        )
        self.sigmoid = nn.Sigmoid()
        self.mlp_common = nn.Sequential(
            nn.Conv2d(self.input_channel, self.input_channel // reduction, 1),
            nn.PReLU(),
            nn.Conv2d(self.input_channel // reduction, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, ir, rgb):
        B, C, H, W = ir.shape
        ir_fea = self.conv1(ir)
        rgb_fea = self.conv2(rgb)
        # ------diff_fea_ir to enchance------#
        diff_fea_ir = (ir_fea - rgb_fea) / 2
        avg_ir = self.max_pool(diff_fea_ir).view(B, self.input_channel)
        avg_ir_se = self.mlp_ir(avg_ir).view(B, self.input_channel, 1)
        att_map_ir = self.sigmoid(avg_ir_se).view(B, self.input_channel, 1)
        channel_weights_ir = att_map_ir.reshape(B, self.input_channel, 1, 1)
        diff_enhance_ir = diff_fea_ir * channel_weights_ir
        # ------diff_fea_rgb to enchance------#
        diff_fea_rgb = (rgb_fea - ir_fea) / 2
        avg_rgb = self.max_pool(diff_fea_rgb).view(B, self.input_channel)
        avg_rgb_se = self.mlp_rgb(avg_rgb).view(B, self.input_channel, 1)
        att_map_rgb = self.sigmoid(avg_rgb_se).view(B, self.input_channel, 1)
        channel_weights_rgb = att_map_rgb.reshape(B, self.input_channel, 1, 1)
        diff_enhance_rgb = diff_fea_rgb * channel_weights_rgb
        # ------common_fea to enhance----------#
        common_fea = (ir_fea + rgb_fea) / 2
        avg_common = self.avg_pool(common_fea).view(B, self.input_channel, 1, 1)  # 4 128 1 1
        att_map_common = self.mlp_common(avg_common).reshape(B, 2, 1, 1, 1).permute(1, 0, 2, 3, 4)  # 2,B,C,H,W
        common_enhance_fea = common_fea * att_map_common[0] + common_fea * att_map_common[1]
        fus_res = diff_enhance_ir + diff_enhance_rgb + common_enhance_fea
        
        return fus_res

class AffineTransform(nn.Module):
    def __init__(self, in_channels):
        super(AffineTransform, self).__init__()
        self.in_channels = in_channels
        self.fc1_1 = BasicConv(self.in_channels, self.in_channels, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=False)
        self.fc1_2 = BasicConv(self.in_channels, self.in_channels, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=False)

        self.fc2_1 = BasicConv(self.in_channels, self.in_channels, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=False)
        self.fc2_2 = BasicConv(self.in_channels, self.in_channels, 1, 1, activation=nn.LeakyReLU(0.2), use_bn=False)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        gamma = self.avg_pool(x)
        gamma = self.fc1_1(gamma)
        gamma = self.fc1_2(gamma)
        gamma = self.sigmoid(gamma)

        beta = self.avg_pool(x)
        beta = self.fc2_1(beta)
        beta = self.fc2_2(beta)
        beta = self.sigmoid(beta)

        x = (1 + gamma) * x + beta
        return x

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

class Text_to_Vision(nn.Module):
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
    def forward(self, text, visual):#6 1024 , 4 C H W
        B, C, H, W = visual.shape
        visual_embeddings = visual.reshape(B, C, H * W).permute(0, 2, 1)
        text_embeddings = text.expand(B, -1, -1)#B K C
        visual_embeddings = self.visual_proj(visual_embeddings)#B C N
        text_embeddings = self.text_proj(text_embeddings)
        visual_embeddings = visual_embeddings + self.cross_attn(visual_embeddings, text_embeddings, text_embeddings)
        visual_embeddings = self.out_proj(visual_embeddings)

        visual_fea = visual_embeddings.reshape(B, C, H, W)
        return visual_fea



class Residual_Vector(nn.Module):
    def __init__(self, input_channels = [32, 64, 128], output_channels = [32, 32, 64]):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.conv_2 = nn.Conv2d(self.input_channels[1], 2048, kernel_size=1)
        self.conv_3 = nn.Conv2d(self.input_channels[2], 2048, kernel_size=1)
        self.pool_1 = nn.AdaptiveAvgPool2d((7, 7))

        self.conv_5 = nn.Conv2d(2048, self.output_channels[1], kernel_size=1)
        self.conv_6 = nn.Conv2d(2048, self.output_channels[2], kernel_size=1)
        self.pool_2 = nn.AdaptiveAvgPool2d(1)


    def forward(self, sr_feas, clip_fea):#64 112 112, 128 64 64 ||||| 2048 7 7

        sr_2 = self.conv_2(sr_feas[1])
        sr_2 = self.pool_1(sr_2)
        vector_sr_2 = sr_2 / sr_2.norm(dim=1, keepdim=True)

        sr_3 = self.conv_3(sr_feas[2])
        sr_3 = self.pool_1(sr_3)
        vector_sr_3= sr_3 / sr_3.norm(dim=1, keepdim=True)
        vector_clip = clip_fea / clip_fea.norm(dim=1, keepdim=True)

        residual_vector_2 = vector_sr_2 - vector_clip
        residual_vector_2 = self.conv_5(residual_vector_2)
        residual_vector_2 = self.pool_2(residual_vector_2)
        residual_vector_2 = residual_vector_2 / residual_vector_2.norm(dim=1, keepdim=True)

        residual_vector_3 = vector_sr_3 - vector_clip
        residual_vector_3 = self.conv_6(residual_vector_3)
        residual_vector_3 = self.pool_2(residual_vector_3)
        residual_vector_3 = residual_vector_3 / residual_vector_3.norm(dim=1, keepdim=True)

        return [residual_vector_3, residual_vector_2]

    
class FusionNet(nn.Module):
    def __init__(self, model_prompt, model_sr_ir, model_sr_rgb):
        super(FusionNet, self).__init__()
        base_channel = 32
        self.encoder_ir = Encoder()
        self.encoder_rgb = Encoder()
        self.decoder_ir = Decoder()
        self.decoder_rgb = Decoder()
        self.fusion_module_1 = FusionModule(base_channel)
        self.fusion_module_2 = FusionModule(base_channel * 2)
        self.fusion_module_3 = FusionModule(base_channel * 4)
        #----------------------------------------------------#
        self.model_prompt = model_prompt
        self.model_sr_ir = model_sr_ir
        self.model_sr_rgb = model_sr_rgb

        self.text_to_vision_ir_1 = Text_to_Vision(visual_dim = base_channel, text_dim = 1024, output_dim = 256, dropout = 0.1, nhead = 4)
        self.text_to_vision_ir_2 = Text_to_Vision(visual_dim = base_channel * 2, text_dim = 1024, output_dim = 256, dropout = 0.1, nhead = 4)
        self.text_to_vision_ir_3 = Text_to_Vision(visual_dim = base_channel * 4, text_dim = 1024, output_dim = 256, dropout = 0.1, nhead = 4)

        self.text_to_vision_rgb_1 = Text_to_Vision(visual_dim = base_channel, text_dim = 1024, output_dim = 256, dropout = 0.1, nhead = 4)
        self.text_to_vision_rgb_2 = Text_to_Vision(visual_dim = base_channel * 2, text_dim = 1024, output_dim = 256, dropout = 0.1, nhead = 4)
        self.text_to_vision_rgb_3 = Text_to_Vision(visual_dim = base_channel * 4, text_dim = 1024, output_dim = 256, dropout = 0.1, nhead = 4)

        self.residual_vector_ir = Residual_Vector(input_channels = [32, 64, 128], output_channels = [32, 32, 64])
        self.residual_vector_rgb = Residual_Vector(input_channels = [32, 64, 128], output_channels = [32, 32, 64])
    def forward(self, input_ir, input_rgb, ir_3channel, rgb_3channel):
        #-----------feature extractor-------------------------#
        ir_1, ir_2, ir_3 = self.encoder_ir(input_ir) #32 112 112->64,56,56->128,28,28
        rgb_1, rgb_2, rgb_3 = self.encoder_rgb(input_rgb)
        with torch.no_grad():
            _, _, text_prompt, clip_ir, clip_rgb = self.model_prompt(ir_3channel, rgb_3channel)#cls dim 6 1024
            _, en_ir, de_ir = self.model_sr_ir(input_ir)
            _, en_rgb, de_rgb = self.model_sr_rgb(input_rgb)
        #------------text to vision prompt--------------------#
        # align_ir_1 = self.text_to_vision_ir_1(text_prompt, ir_1)
        align_ir_2 = self.text_to_vision_ir_2(text_prompt, ir_2)
        align_ir_3 = self.text_to_vision_ir_3(text_prompt, ir_3)

        # align_rgb_1 = self.text_to_vision_rgb_1(text_prompt, rgb_1)
        align_rgb_2 = self.text_to_vision_rgb_2(text_prompt, rgb_2)
        align_rgb_3 = self.text_to_vision_rgb_3(text_prompt, rgb_3)

        #-----------feature fusion----------------------------#
        fus_1 = self.fusion_module_1(ir_1, rgb_1)
        fus_2 = self.fusion_module_2(align_ir_2, align_rgb_2)
        fus_3 = self.fusion_module_3(align_ir_3, align_rgb_3)
        #----------image reconstruction-----------------------#
        res_ir, at_ir = self.decoder_ir(fus_1, fus_2, fus_3)#64,32
        res_rgb, at_rgb = self.decoder_rgb(fus_1, fus_2, fus_3)
        # ---------computer residual verctor-------------------#
        res_vec_ir = self.residual_vector_ir(en_ir, clip_ir)  # 64 1 1, 32 1 1, 32 1 1
        res_vec_rgb = self.residual_vector_rgb(en_rgb, clip_rgb)
        guide_vec_ir_1 = de_ir[0] * res_vec_ir[0]
        guide_vec_ir_2 = de_ir[1] * res_vec_ir[1]
        # guide_vec_ir_3 = de_ir[2] * res_vec_ir[2]
        guide_vec_rgb_1 = de_rgb[0] * res_vec_rgb[0]
        guide_vec_rgb_2 = de_rgb[1] * res_vec_rgb[1]
        # guide_vec_rgb_3 = de_rgb[2] * res_vec_rgb[2]
        guide_vec_ir = [guide_vec_ir_1, guide_vec_ir_2]
        guide_vec_rgb = [guide_vec_rgb_1, guide_vec_rgb_2]

        af_vec_ir_1 = at_ir[0] * res_vec_ir[0]
        af_vec_ir_2 = at_ir[1] * res_vec_ir[1]
        # af_vec_ir_3 = at_ir[2] * res_vec_ir[2]
        af_vec_rgb_1 = at_rgb[0] * res_vec_rgb[0]
        af_vec_rgb_2 = at_rgb[1] * res_vec_rgb[1]
        # af_vec_rgb_3 = at_rgb[2] * res_vec_rgb[2]
        af_vec_ir = [af_vec_ir_1, af_vec_ir_2]
        af_vec_rgb = [af_vec_rgb_1, af_vec_rgb_2]

        return res_ir, res_rgb, af_vec_ir, guide_vec_ir, af_vec_rgb, guide_vec_rgb