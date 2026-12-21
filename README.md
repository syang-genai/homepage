# Shan Yang

I optimize LLM inference on NVIDIA GPUs and Apple Silicon. My work in [SGLang](https://github.com/sgl-project/sglang) and [vLLM-Metal](https://github.com/vllm-project/vllm-metal) focuses on reducing memory traffic in attention kernels, running low-precision models on older GPUs, and scheduling prefill and decode together.

[GitHub](https://github.com/syang-genai) · [SGLang contributions](https://github.com/sgl-project/sglang/pulls?q=is%3Apr+author%3Asyang-genai+is%3Amerged) · [vLLM-Metal contributions](https://github.com/vllm-project/vllm-metal/pulls?q=is%3Apr+author%3Asyang-genai+is%3Amerged)

## SGLang · DeepSeek-V4.1 on NVIDIA Ampere

[4 merged pull requests](https://github.com/sgl-project/sglang/pulls?q=is%3Apr+author%3Asyang-genai+is%3Amerged) as of December 2026

- **Prefill attention.** I fused the indexer's 32 per-head dot products and score reduction into one Triton kernel. This avoids writing and rereading a BF16 intermediate of up to **1 GiB per chunk**. All 48 configurations in my A100 tuning sweep matched the reference bit for bit. [#54322](https://github.com/sgl-project/sglang/pull/54322)
- **Decode latency.** I enabled fused mHC post-processing, combination and normalization on SM80. At 48 rows on an A100, GPU time fell from **13.6 to 7.7 µs** per layer boundary in a CUDA graph microbenchmark. [#54279](https://github.com/sgl-project/sglang/pull/54279)
- **FP8 compatibility.** I added E4M3 byte decoding for paged KV cache dequantization and Engram table lookups on GPUs without native FP8 conversion support. [#54581](https://github.com/sgl-project/sglang/pull/54581)

**Open pull requests** · I’m extending the SM80 implementation with Triton kernels for [sparse MLA](https://github.com/sgl-project/sglang/pull/55565), [block-scaled FP8 GEMM](https://github.com/sgl-project/sglang/pull/55568) and [MXFP4 MoE](https://github.com/sgl-project/sglang/pull/55509).

## vLLM-Metal · LLM serving on Apple Silicon

[9 merged pull requests](https://github.com/vllm-project/vllm-metal/pulls?q=is%3Apr+author%3Asyang-genai+is%3Amerged) as of December 2026

I implemented grouped-query attention (GQA) kernels for TurboQuant and integrated them into the decode path. I also changed how mixed batches split prefill and decode work, then enabled concurrent execution of the two kernels.

| Serving benchmark on Apple M5 · Qwen3-4B-4bit | Output throughput | Latency | Merged PRs |
| --- | ---: | --- | --- |
| TurboQuant decode, 8K input, 4 concurrent requests | **+18.6%** | 15% lower median time per output token | [#1174](https://github.com/vllm-project/vllm-metal/pull/1174) · [#1185](https://github.com/vllm-project/vllm-metal/pull/1185) |
| Mixed batches, prefill-heavy workload | **+18.6%** | 28% lower median time to first token | [#1159](https://github.com/vllm-project/vllm-metal/pull/1159) |

I measured each change separately with `vllm bench serve`. The mixed-batch follow-up removed the minimum decode-work threshold once the two kernels could run concurrently. [#1189](https://github.com/vllm-project/vllm-metal/pull/1189)

**Sliding-window attention.** I fixed how the backend detects Gemma 3’s sliding windows, bounded GQA decode work to the active window, and routed eligible layers through the optimized kernel. [#1377](https://github.com/vllm-project/vllm-metal/pull/1377) · [#1358](https://github.com/vllm-project/vllm-metal/pull/1358) · [#1401](https://github.com/vllm-project/vllm-metal/pull/1401)

---

## MFTF: Mask-free Training-free Object Level Layout Control Diffusion Model

![plot](./docs/MFTF-diffusion.png)
**Text-to-image generation models have revolutionized content creation, but diffusion-based vision-language models still face challenges in precisely controlling the shape, appearance, and positional placement of objects in generated images using text guidance alone. Existing global image editing models rely on additional masks or images as guidance to achieve layout control, often requiring retraining of the model. While local object-editing models allow modifications to object shapes, they lack the capability to control object positions. To address these limitations, we propose the Mask-free Training-free Object-Level Layout Control Diffusion Model (MFTF), which provides precise control over object positions without requiring additional masks or images. The MFTF model supports both single-object and multi-object positional adjustments, such as translation and rotation, while enabling simultaneous layout control and object semantic editing. The MFTF model employs a parallel denoising process for both the source and target diffusion models. During this process, attention masks are dynamically generated from the cross-attention layers of the source diffusion model and applied to queries from the self-attention layers to isolate objects. These queries, generated in the source diffusion model, are then adjusted according to the layout control parameters and re-injected into the self-attention layers of the target diffusion model. This approach ensures accurate and precise positional control of objects. [[Paper](https://arxiv.org/abs/2412.01284v2)]**

### Model Architechture
![plot](./docs/architechture.png)


### Model Results
![plot](./docs/experiment.png)

### Citation
```bibtex
@misc{yang2024mftf,
    title={MFTF: Mask-free Training-free Object Level Layout Control Diffusion Model},
    author={Shan Yang},
    year={2024},
    eprint={2412.01284},
    archivePrefix={arXiv},
    primaryClass={cs.CV}
}
```
## Reduce SwiGLU Peak Memory via Triton Kernel Fusion 
In LLMs, the Feed-Forward Network (FFN), a core component of each Transformer block, typically comprises the majority of model parameters—often 50–60% or more. During training, FFN activation memory scales linearly with sequence length, making it an important target for memory optimization.

* **Challenge**: The challenge is to further optimize memory usage for SwiGLU layers while maintaining training and inference speed, leveraging the optimized kernels already provided by PyTorch.
  
* **Solution**: Use Triton to implement a fused SwiGLU kernel that optimizes activation memory usage, specifically by reducing the intermediate activations stored during the forward pass for backpropagation and performing in-place parameter updates.

* **Benchmark**: Reduced memory usage by **32%** at sequence length 16,000, maintaining forward speed and improving backward speed by **3.3%**.

| ![](swiglu_memory_full.png) | ![](swiglu_speed_backward.png) | ![](swiglu_speed_forward.png) |
|---|---|---|
| Figure 1: Peak memory reduction for SwiGLU using Triton kernel fusion. | Figure 2: SwiGLU backward computation speed increased by 3.3%. | Figure 3: SwiGLU forward computation speed remained unchanged. |

## Layered Rendering Diffusion Model
### Latent Diffuse Model
The **latent diffusion model** can further reduce the time of the forward and reverse processes by performing the diffusion in the latent space without reducing synthesis quality (Rombach et al., 2022). The architecture of the latent diffusion model is shown in Figure 2. The latent diffusion model includes two stages: 
1. The first stage contains a **VAE** (Razavi et al., 2019) or **VQGAN** (Esser et al., 2021) model. The encoder $`\varepsilon`$ encodes $`x`$ into the latent space $`z`$, and the decoder $`D`$ decodes $`z`$ into the image space.
2. In the second stage, forward and reverse diffusion happens in the latent space $`z`$, thus reducing the training and inference time.
The conditions are added to the diffusion model after being embedded using the encoder $`\tau_{\theta}`$. The encoded conditions are queried in the cross-attention layers of the modified U-Net $`\epsilon_{\theta}`$ model.

<figure>
  <img src="Fig3-LD.png">
  <figcaption>Figure 2. The architecture of latent diffuse model (Rombach et al.,2022) </figcaption>
</figure>

### Layered Rendering Diffusion Model
Control the layout of the images generated from the diffusion model, **_without retraining or fine-tuning_**, and achieve better semantic alignment.
<figure>
  <img src="Fig3.png">
</figure>
The algorithm of layer rendering model is shown below:
<figure>
  <img src="Fig-algorithm.png">
</figure>


### Unoffical Implementation
Since the paper did not publish the implementation, I have implemented the approach described in the paper without strictly following the algorithm due to some confusion in the model description. Therefore, this implementation takes the essence of the algorithm, which adds vision guidance to the noise image in the latent space. The current implementation follows the steps below:

1. Modify only the "up_attention" module in the U-Net, selecting the attention map with the top-k intensities. Then, go through a single sampling step and generate the vision guidance by weighting the layout with the attention map.
2. The weighted mask is then added to the random noise for image generation.
3. The following algorithm exactly follows the algorithm shown above.

### Result of this Implementation
This is the image generated in the <a href="https://drive.google.com/file/d/1KcNvrjh7k5G4FFbzeMfdGruA-o0Y4XZB/view?usp=share_link">layer rendering diffusion model colab </a>
<figure>
  <img src="layout.png">
</figure>

## Qwen-Finance-LLM
Developed an intelligent financial agent leveraging the Qwen3-8B large language model to deliver advanced financial knowledge Q&A, investment analysis, instantaneous stock lookups, and real-time financial news insights. Implemented Supervised Fine-Tuning (SFT) under constrained GPU environments using QLoRA combined with FlashAttention, achieving more than an 80% reduction in memory utilization while doubling token throughput. Further enhanced model alignment through GRPO-based reinforcement learning, utilizing the Qwen3-14B model as a reward model (deployed via vLLM), resulting in a 13% performance uplift on financial domain benchmarks. Designed and deployed real-time agent capabilities by integrating the Alpha Vantage MCP Server with Google AgentADK, enabling seamless access to live market data and financial news feeds.

<figure>
  <img src="google-adk.png">
</figure>


## Text-to-SQL RAG Chatbot based on Instruction Fine-tuned Llama (7B) Model
This project contains two parts: 
1. Instruction fine-tuning Llama model on Text-to-SQL dataset.
2. Constructed a vector database to enhance Llama’s performance utilizing the Retrieval-Augmented Generation (RAG) technique and the Langchain framework. And developed a Gradio chat web demo.
![download model](model_overview.png)
3. Best model pushed to huggingface: https://huggingface.co/SHSH0819/Text2SQL-llama2/tree/main
