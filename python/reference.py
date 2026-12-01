"""Independent full-prefix NumPy oracle reading the source checkpoint."""
import json

import numpy as np

from prepare import safetensors, tensor


class Reference:
    def __init__(self, folder):
        self.config = json.loads((folder / "config.json").read_text())
        self.source = safetensors(folder / "model.safetensors")
        self.weights = {}
        embedding = "model.embed_tokens.weight"
        if embedding not in self.source[0]:
            embedding = "lm_head.weight"
        self.embedding = self.weight(embedding)
        self.output = self.embedding if self.config["tie_word_embeddings"] else self.weight("lm_head.weight")

    def weight(self, name):
        if name not in self.weights:
            self.weights[name] = tensor(self.source, name)
        return self.weights[name]

    def __call__(self, tokens):
        c = self.config
        length = len(tokens)
        nh, nk = c["num_attention_heads"], c["num_key_value_heads"]
        head = c.get("head_dim", c["hidden_size"] // nh)
        time = np.arange(length, dtype=np.float32)
        angular = c["rope_theta"] ** (-np.arange(0, head, 2, dtype=np.float32) / head)
        phases = (time[:, None] * angular)[None, :, :]
        cosine, sine = np.cos(phases), np.sin(phases)
        future = np.triu(np.ones((length, length), dtype=bool), 1)

        def rotation(values, heads):
            a, b = np.split(values.reshape(length, heads, head).transpose(1, 0, 2), 2, axis=-1)
            return np.concatenate((a * cosine - b * sine, b * cosine + a * sine), axis=-1)

        def norm(x, name):
            return x * self.weight(name) / np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + c["rms_norm_eps"])

        x = self.embedding[tokens]
        for l in range(c["num_hidden_layers"]):
            p = f"model.layers.{l}."

            def project(a, key):
                y = a @ self.weight(p + key + ".weight").T
                if p + key + ".bias" in self.source[0]:
                    y += self.weight(p + key + ".bias")
                return y

            h = norm(x, p + "input_layernorm.weight")
            q = rotation(project(h, "self_attn.q_proj"), nh)
            k = rotation(project(h, "self_attn.k_proj"), nk)
            v = project(h, "self_attn.v_proj").reshape(length, nk, head).transpose(1, 0, 2)
            k, v = (np.repeat(a, nh // nk, axis=0) for a in (k, v))
            scores = (q @ k.transpose(0, 2, 1)) / np.float32(np.sqrt(head))
            scores[:, future] = -np.inf
            weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            weights /= weights.sum(axis=-1, keepdims=True)
            attended = (weights @ v).transpose(1, 0, 2).reshape(length, nh * head)
            x = x + project(attended, "self_attn.o_proj")
            h = norm(x, p + "post_attention_layernorm.weight")
            gate = project(h, "mlp.gate_proj")
            activated = gate / (1 + np.exp(-gate))
            x = x + project(activated * project(h, "mlp.up_proj"), "mlp.down_proj")
        return norm(x[-1], "model.norm.weight") @ self.output.T
