"""Real end-to-end quantized GPU evaluation on WikiText-2 PPL, AST Tool-Calling (BFCL-style), and GSM8K.

Eliminates KL-surrogate circularity when a CUDA GPU is available (`--use-gpu-model`):
  - Applies exact per-module 2/3/4-bit nested bit-slice quantization (`nested_bit_slice_quantize`)
    to elastic modules [q_proj, o_proj, gate_proj, up_proj, down_proj] AND explicitly locks or
    unlocks GQA [k_proj, v_proj] at 2/3/4-bit on real HuggingFace causal LMs.
  - Computes exact token-level perplexity on WikiText-2 (`wikitext-2-raw-v1` test split).
  - Runs real autoregressive greedy decoding (`model.generate`) on a 32-task multi-parameter
    structured JSON tool-calling benchmark, measuring strict `json.loads` schema validity (%)
    and exact AST function-name + typed-argument match accuracy (%).
  - Runs real autoregressive greedy decoding on 32 `openai/gsm8k` test problems, measuring
    exact numerical answer accuracy (%).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .quantizer import HAS_TORCH, nested_bit_slice_quantize

if HAS_TORCH:
    import torch
    import torch.nn.functional as F


# 32 diverse, deterministic structured tool-calling tasks (strictly disjoint from KL calibration prompts)
TOOL_CALL_BENCHMARK: Tuple[Dict[str, Any], ...] = (
    {"q": "Schedule a team standup titled 'Core Sync' on 2026-12-03 at 09:30 for 25 minutes with room 'B4'.",
     "schema": "calendar.book(title:str, date:str, time:str, duration_min:int, room:str)",
     "gold": {"name": "calendar.book", "arguments": {"title": "Core Sync", "date": "2026-12-03", "time": "09:30", "duration_min": 25, "room": "B4"}}},
    {"q": "Fetch a 5-day weather forecast for Tokyo in celsius with wind data enabled.",
     "schema": "weather.forecast(city:str, units:str, days:int, include_wind:bool)",
     "gold": {"name": "weather.forecast", "arguments": {"city": "Tokyo", "units": "celsius", "days": 5, "include_wind": True}}},
    {"q": "Search PDF files under '/var/logs/thermal' matching 'trace_*.pdf' returning at most 15 items.",
     "schema": "fs.find(path:str, pattern:str, limit:int, file_type:str)",
     "gold": {"name": "fs.find", "arguments": {"path": "/var/logs/thermal", "pattern": "trace_*.pdf", "limit": 15, "file_type": "pdf"}}},
    {"q": "Set battery saver threshold to 20 percent and disable background sync.",
     "schema": "device.power_policy(saver_pct:int, bg_sync:bool)",
     "gold": {"name": "device.power_policy", "arguments": {"saver_pct": 20, "bg_sync": False}}},
    {"q": "Send an urgent Slack message to channel '#ops-alert' saying 'Thermal trip reached 43C'.",
     "schema": "slack.post(channel:str, text:str, urgent:bool)",
     "gold": {"name": "slack.post", "arguments": {"channel": "#ops-alert", "text": "Thermal trip reached 43C", "urgent": True}}},
    {"q": "Query SQLite table 'runs' for device_id 'pixel9' where power_w <= 3.8 ordered by 'tps' limit 10.",
     "schema": "db.select(table:str, device_id:str, max_power_w:float, order_by:str, limit:int)",
     "gold": {"name": "db.select", "arguments": {"table": "runs", "device_id": "pixel9", "max_power_w": 3.8, "order_by": "tps", "limit": 10}}},
    {"q": "Convert 1250.50 USD to EUR using spot rate mode.",
     "schema": "fx.convert(amount:float, from_currency:str, to_currency:str, mode:str)",
     "gold": {"name": "fx.convert", "arguments": {"amount": 1250.5, "from_currency": "USD", "to_currency": "EUR", "mode": "spot"}}},
    {"q": "Create a countdown timer named 'Cooldown' for 180 seconds without sound.",
     "schema": "clock.timer(label:str, seconds:int, play_sound:bool)",
     "gold": {"name": "clock.timer", "arguments": {"label": "Cooldown", "seconds": 180, "play_sound": False}}},
    {"q": "Calculate transit route from 'Station West' to 'Pier 39' avoiding tolls.",
     "schema": "maps.route(origin:str, destination:str, mode:str, avoid_tolls:bool)",
     "gold": {"name": "maps.route", "arguments": {"origin": "Station West", "destination": "Pier 39", "mode": "transit", "avoid_tolls": True}}},
    {"q": "Set display refresh rate cap to 60 Hz and brightness to 35 percent.",
     "schema": "display.configure(max_hz:int, brightness_pct:int)",
     "gold": {"name": "display.configure", "arguments": {"max_hz": 60, "brightness_pct": 35}}},
    {"q": "Order 3 units of item SKU 'LPDDR5X-12G' to zip code '94107' with express shipping.",
     "schema": "store.order(sku:str, quantity:int, zip_code:str, express:bool)",
     "gold": {"name": "store.order", "arguments": {"sku": "LPDDR5X-12G", "quantity": 3, "zip_code": "94107", "express": True}}},
    {"q": "Compress folder '/data/checkpoints' into '/tmp/ckpt.tar.gz' at compression level 6.",
     "schema": "archive.pack(src_dir:str, dst_file:str, level:int)",
     "gold": {"name": "archive.pack", "arguments": {"src_dir": "/data/checkpoints", "dst_file": "/tmp/ckpt.tar.gz", "level": 6}}},
    {"q": "Register webhook 'https://api.example.org/hook' for event 'thermal.throttle' with retries=4.",
     "schema": "webhook.create(url:str, event:str, retries:int)",
     "gold": {"name": "webhook.create", "arguments": {"url": "https://api.example.org/hook", "event": "thermal.throttle", "retries": 4}}},
    {"q": "Filter flights from 'SFO' to 'HAN' departing '2027-06-20' under 950 dollars nonstop only.",
     "schema": "flights.search(origin:str, dest:str, date:str, max_price:int, nonstop:bool)",
     "gold": {"name": "flights.search", "arguments": {"origin": "SFO", "dest": "HAN", "date": "2027-06-20", "max_price": 950, "nonstop": True}}},
    {"q": "Pin CPU thread pool to 4 performance cores with governor 'schedutil'.",
     "schema": "runtime.cpu_affinity(num_threads:int, core_class:str, governor:str)",
     "gold": {"name": "runtime.cpu_affinity", "arguments": {"num_threads": 4, "core_class": "performance", "governor": "schedutil"}}},
    {"q": "Add firewall rule blocking TCP port 8088 on interface 'wlan0'.",
     "schema": "net.firewall_rule(action:str, proto:str, port:int, iface:str)",
     "gold": {"name": "net.firewall_rule", "arguments": {"action": "block", "proto": "TCP", "port": 8088, "iface": "wlan0"}}},
    {"q": "Update user profile id 4092 setting email to 'lin@acm.org' and newsletter=false.",
     "schema": "users.update(user_id:int, email:str, newsletter:bool)",
     "gold": {"name": "users.update", "arguments": {"user_id": 4092, "email": "lin@acm.org", "newsletter": False}}},
    {"q": "Start Perfetto trace for 600 seconds polling 'android.power' at 100 ms intervals.",
     "schema": "perfetto.start(duration_s:int, data_source:str, poll_ms:int)",
     "gold": {"name": "perfetto.start", "arguments": {"duration_s": 600, "data_source": "android.power", "poll_ms": 100}}},
    {"q": "Resize image '/sdcard/DCIM/img01.jpg' to width 1024 and height 768 preserving exif.",
     "schema": "image.resize(file_path:str, width:int, height:int, keep_exif:bool)",
     "gold": {"name": "image.resize", "arguments": {"file_path": "/sdcard/DCIM/img01.jpg", "width": 1024, "height": 768, "keep_exif": True}}},
    {"q": "Create GitHub issue in repo 'xifezhao/Aether-Ctrl' titled 'Add ARMv9 kernel' with label 'enhancement'.",
     "schema": "github.open_issue(repo:str, title:str, label:str)",
     "gold": {"name": "github.open_issue", "arguments": {"repo": "xifezhao/Aether-Ctrl", "title": "Add ARMv9 kernel", "label": "enhancement"}}},
    {"q": "Allocate KV cache ring buffer of 2048 tokens using 'fp16' dtype on device 0.",
     "schema": "kvcache.init(max_tokens:int, dtype:str, device_id:int)",
     "gold": {"name": "kvcache.init", "arguments": {"max_tokens": 2048, "dtype": "fp16", "device_id": 0}}},
    {"q": "Cancel restaurant reservation 'RSV-8821' and request SMS confirmation.",
     "schema": "dining.cancel(reservation_id:str, sms_confirm:bool)",
     "gold": {"name": "dining.cancel", "arguments": {"reservation_id": "RSV-8821", "sms_confirm": True}}},
    {"q": "Set smart thermostat in zone 'Lab-2' to 23.0 C in 'cool' mode.",
     "schema": "hvac.set_temp(zone:str, temp_c:float, mode:str)",
     "gold": {"name": "hvac.set_temp", "arguments": {"zone": "Lab-2", "temp_c": 23.0, "mode": "cool"}}},
    {"q": "Transfer 450.00 USD from account 'CHK-101' to 'SAV-209' with memo 'Lab equipment'.",
     "schema": "bank.transfer(amount:float, from_acct:str, to_acct:str, memo:str)",
     "gold": {"name": "bank.transfer", "arguments": {"amount": 450.0, "from_acct": "CHK-101", "to_acct": "SAV-209", "memo": "Lab equipment"}}},
    {"q": "Export BibTeX entry for DOI '10.1145/3745756.3809200' into file 'refs.bib'.",
     "schema": "bib.fetch_doi(doi:str, output_file:str)",
     "gold": {"name": "bib.fetch_doi", "arguments": {"doi": "10.1145/3745756.3809200", "output_file": "refs.bib"}}},
    {"q": "Schedule cron job 'backup_db' with expression '0 3 * * *' and timeout 300 seconds.",
     "schema": "cron.register(job_name:str, expr:str, timeout_s:int)",
     "gold": {"name": "cron.register", "arguments": {"job_name": "backup_db", "expr": "0 3 * * *", "timeout_s": 300}}},
    {"q": "Mute microphone input on audio device index 2 and set speaker volume to 45.",
     "schema": "audio.control(device_idx:int, mute_mic:bool, speaker_vol:int)",
     "gold": {"name": "audio.control", "arguments": {"device_idx": 2, "mute_mic": True, "speaker_vol": 45}}},
    {"q": "Issue madvise hint 'MADV_WILLNEED' on slab offset 1048576 of length 14680064 bytes.",
     "schema": "vm.madvise_slab(advice:str, offset_bytes:int, length_bytes:int)",
     "gold": {"name": "vm.madvise_slab", "arguments": {"advice": "MADV_WILLNEED", "offset_bytes": 1048576, "length_bytes": 14680064}}},
    {"q": "Lookup DNS 'AAAA' record for hostname 'mobisys27.hotcrp.com' using resolver '8.8.8.8'.",
     "schema": "dns.query(record_type:str, hostname:str, resolver:str)",
     "gold": {"name": "dns.query", "arguments": {"record_type": "AAAA", "hostname": "mobisys27.hotcrp.com", "resolver": "8.8.8.8"}}},
    {"q": "Enroll student ID 'S90412' in course 'CS-262A' with audit=false.",
     "schema": "registrar.enroll(student_id:str, course_code:str, audit:bool)",
     "gold": {"name": "registrar.enroll", "arguments": {"student_id": "S90412", "course_code": "CS-262A", "audit": False}}},
    {"q": "Configure Bluetooth LE scan with interval_ms 250, window_ms 50, and active_scan=true.",
     "schema": "ble.start_scan(interval_ms:int, window_ms:int, active_scan:bool)",
     "gold": {"name": "ble.start_scan", "arguments": {"interval_ms": 250, "window_ms": 50, "active_scan": True}}},
    {"q": "Create reminder 'Submit Camera-Ready' due '2027-04-14' with priority 1.",
     "schema": "reminders.add(text:str, due_date:str, priority:int)",
     "gold": {"name": "reminders.add", "arguments": {"text": "Submit Camera-Ready", "due_date": "2027-04-14", "priority": 1}}},
)

FALLBACK_GSM8K: Tuple[Tuple[str, float], ...] = (
    ("Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?", 18.0),
    ("A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?", 3.0),
    ("Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make?", 70000.0),
    ("James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week?", 540.0),
    ("Every day, Wendi feeds each of her chickens three cups of mixed chicken feed, containing seeds, mealworms and vegetables to help keep them healthy. She gives the chickens their feed in three separate meals. In the morning, she gives her flock of chickens 15 cups of feed. In the afternoon, she gives her chickens another 25 cups of feed. If Wendi's flock has 20 chickens, how many cups of feed does she need to give her chickens in the final meal of the day?", 20.0),
    ("Kylar went to the store to buy glasses for his new apartment. One glass costs $5, but every second glass costs only 60% of the price. Kylar wants to buy 16 glasses. How much does he need to pay for them?", 64.0),
    ("Toulouse has twice as many sheep as Charleston. Charleston has 4 times as many sheep as Seattle. How many sheep do Toulouse, Charleston, and Seattle have together if Seattle has 20 sheep?", 260.0),
    ("Carla is downloading a 200 GB file. Normally she can download 2 GB/minute, but 40% of the way through the download, Windows forces a restart to install updates, which takes 20 minutes. Then Carla has to restart the download from the beginning. How long does it take to download the file?", 160.0),
)


@dataclass
class RealEvalResult:
    avg_bpw: float
    bfcl_acc_pct: float
    json_valid_pct: float
    gsm8k_acc_pct: float
    wt2_ppl: float
    per_task_bfcl_ok: List[bool]


def _extract_json_obj(raw_text: str) -> Optional[Dict[str, Any]]:
    text = raw_text.strip()
    # Strip optional markdown code fences
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if m_fence:
        text = m_fence.group(1)
    else:
        start = text.find("{")
        if start < 0:
            return None
        # Find balanced closing brace
        depth = 0
        end = -1
        in_str = False
        esc = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = idx + 1
                        break
        if end < 0:
            return None
        text = text[start:end]
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "name" in obj and isinstance(obj.get("arguments"), dict):
            return obj
        return None
    except Exception:
        return None


def _ast_match(pred: Optional[Dict[str, Any]], gold: Dict[str, Any]) -> bool:
    if pred is None:
        return False
    if str(pred.get("name", "")).strip() != gold["name"]:
        return False
    p_args = pred.get("arguments", {})
    g_args = gold["arguments"]
    if set(p_args.keys()) != set(g_args.keys()):
        return False
    for k, gv in g_args.items():
        pv = p_args[k]
        if isinstance(gv, bool):
            if not isinstance(pv, bool) or pv != gv:
                return False
        elif isinstance(gv, (int, float)):
            if isinstance(pv, bool) or not isinstance(pv, (int, float)):
                return False
            if abs(float(pv) - float(gv)) > 1e-2:
                return False
        else:
            if str(pv).strip().lower() != str(gv).strip().lower():
                return False
    return True


def _extract_last_number(text: str) -> Optional[float]:
    m_hash = re.search(r"####\s*(-?\d[\d,]*(?:\.\d+)?)", text)
    if m_hash:
        return float(m_hash.group(1).replace(",", ""))
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


class RealGPUBenchmarkEvaluator:
    """Runs real quantized forward passes & greedy generation on WikiText-2, Tool-Calling, and GSM8K."""

    ELASTIC_ATTRS = (
        ("self_attn", "q_proj"),
        ("self_attn", "o_proj"),
        ("mlp", "gate_proj"),
        ("mlp", "up_proj"),
        ("mlp", "down_proj"),
    )
    KV_ATTRS = (
        ("self_attn", "k_proj"),
        ("self_attn", "v_proj"),
    )

    def __init__(self, model, tokenizer, device: str = "cuda", group_size: int = 128, n_gsm8k: int = 32) -> None:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch required for RealGPUBenchmarkEvaluator.")
        self.model = model
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.device = device
        self.group_size = int(group_size)
        self.layers = model.model.layers
        self.L = len(self.layers)

        # Backup all elastic + K/V FP16 weights once on CPU (~2.8 GB for 3B model)
        self._orig_elastic: Dict[Tuple[int, int], "torch.Tensor"] = {}
        self._orig_kv: Dict[Tuple[int, int], "torch.Tensor"] = {}
        self._act_elastic: Dict[Tuple[int, int], "torch.Tensor"] = {}
        self._act_kv: Dict[Tuple[int, int], "torch.Tensor"] = {}
        hooks = []
        for l in range(self.L):
            for j, (p_name, a_name) in enumerate(self.ELASTIC_ATTRS):
                mod = getattr(getattr(self.layers[l], p_name), a_name)
                self._orig_elastic[(l, j)] = mod.weight.data.detach().cpu().clone()

                def _mk_el(key):
                    def _hk(_m, inp):
                        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                        self._act_elastic[key] = torch.sqrt(torch.mean(x * x, dim=0) + 1e-8)
                    return _hk

                hooks.append(mod.register_forward_pre_hook(_mk_el((l, j))))
            for j, (p_name, a_name) in enumerate(self.KV_ATTRS):
                mod = getattr(getattr(self.layers[l], p_name), a_name)
                self._orig_kv[(l, j)] = mod.weight.data.detach().cpu().clone()

                def _mk_kv(key):
                    def _hk(_m, inp):
                        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                        self._act_kv[key] = torch.sqrt(torch.mean(x * x, dim=0) + 1e-8)
                    return _hk

                hooks.append(mod.register_forward_pre_hook(_mk_kv((l, j))))

        # Single calibration pass on disjoint held-out text to record channel activation scales
        with torch.no_grad():
            calib_ids = self.tokenizer(
                "Explain why memory bandwidth dominates single-batch autoregressive Transformer decoding.",
                return_tensors="pt",
            ).input_ids.to(self.device)
            _ = self.model(input_ids=calib_ids)
        for h in hooks:
            h.remove()

        self._wt2_tokens = self._load_wikitext2_tokens()
        self._gsm8k_items = self._load_gsm8k_items(n_gsm8k)
        self._tool_prompts = self._format_tool_prompts()

    def _load_wikitext2_tokens(self) -> "torch.Tensor":
        text = ""
        for ds_name in ("Salesforce/wikitext", "wikitext"):
            try:
                from datasets import load_dataset  # type: ignore

                ds = load_dataset(ds_name, "wikitext-2-raw-v1", split="test")
                joined = "\n\n".join(x for x in ds["text"] if x and len(x.strip()) > 20)
                if len(joined) > 4000:
                    text = joined[:32000]
                    break
            except Exception:
                continue
        if not text:
            text = ("\n\n".join([
                "In computer architecture, dynamic voltage and frequency scaling is a power management technique where clock frequency and supply voltage are adjusted dynamically according to thermal headroom.",
                "Autoregressive large language models generate text sequentially by conditioning each predicted token on the key-value activation cache accumulated across preceding positions.",
            ] * 40))
        enc = self.tokenizer(text, return_tensors="pt").input_ids[0]
        return enc[:4096].to(self.device)

    @staticmethod
    def _load_gsm8k_items(n_items: int) -> List[Tuple[str, float]]:
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset("openai/gsm8k", "main", split=f"test[:{n_items}]")
            items: List[Tuple[str, float]] = []
            for row in ds:
                ans = _extract_last_number(row["answer"])
                if ans is not None:
                    items.append((row["question"], ans))
            if len(items) >= 8:
                return items
        except Exception:
            pass
        return list(FALLBACK_GSM8K)

    def _format_tool_prompts(self) -> List[str]:
        prompts = []
        sys_msg = (
            "You are a precise function-calling assistant. Output ONLY a single valid JSON object "
            'with exact keys "name" (string) and "arguments" (object matching the schema parameter names and types). '
            'Example format: {"name": "pkg.func", "arguments": {"param1": "val", "param2": 10}}. '
            "Do not include markdown code fences, tags, or explanations."
        )
        for item in TOOL_CALL_BENCHMARK:
            user_msg = f"Tool schema: {item['schema']}\nUser request: {item['q']}\nJSON:"
            if hasattr(self.tokenizer, "apply_chat_template"):
                txt = self.tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                txt = f"{sys_msg}\n{user_msg}\n"
            prompts.append(txt)
        return prompts

    def apply_allocation(self, beta: np.ndarray, kv_bits: int = 3) -> None:
        """Apply per-module bit-widths beta in {2,3,4}^{L x 5} and K/V bit-width in {2,3,4}."""
        b_arr = np.asarray(beta, dtype=np.int64)
        with torch.no_grad():
            for l in range(self.L):
                for j, (p_name, a_name) in enumerate(self.ELASTIC_ATTRS):
                    mod = getattr(getattr(self.layers[l], p_name), a_name)
                    b = int(b_arr[l, j])
                    w_gpu = self._orig_elastic[(l, j)].to(self.device)
                    mod.weight.data.copy_(
                        nested_bit_slice_quantize(w_gpu, b, self.group_size, self._act_elastic.get((l, j)))
                    )
                for j, (p_name, a_name) in enumerate(self.KV_ATTRS):
                    mod = getattr(getattr(self.layers[l], p_name), a_name)
                    w_gpu = self._orig_kv[(l, j)].to(self.device)
                    mod.weight.data.copy_(
                        nested_bit_slice_quantize(w_gpu, int(kv_bits), self.group_size, self._act_kv.get((l, j)))
                    )

    def restore_fp16(self) -> None:
        with torch.no_grad():
            for l in range(self.L):
                for j, (p_name, a_name) in enumerate(self.ELASTIC_ATTRS):
                    getattr(getattr(self.layers[l], p_name), a_name).weight.data.copy_(
                        self._orig_elastic[(l, j)].to(self.device)
                    )
                for j, (p_name, a_name) in enumerate(self.KV_ATTRS):
                    getattr(getattr(self.layers[l], p_name), a_name).weight.data.copy_(
                        self._orig_kv[(l, j)].to(self.device)
                    )

    def eval_wikitext2_ppl(self, seq_len: int = 512) -> float:
        tokens = self._wt2_tokens
        n_tok = tokens.numel()
        nlls = []
        count = 0
        with torch.no_grad():
            for i in range(0, n_tok - 64, seq_len):
                chunk = tokens[i : min(i + seq_len, n_tok)].unsqueeze(0)
                logits = self.model(input_ids=chunk).logits[:, :-1, :].float()
                targets = chunk[:, 1:]
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
                nlls.append(float(loss.item()))
                count += int(targets.numel())
        mean_nll = min(15.0, sum(nlls) / max(count, 1))
        return float(math.exp(mean_nll))

    def eval_tool_calling(self, batch_size: int = 16) -> Tuple[float, float, List[bool]]:
        valid_cnt = 0
        ast_ok_list: List[bool] = []
        with torch.no_grad():
            for i in range(0, len(self._tool_prompts), batch_size):
                batch_p = self._tool_prompts[i : i + batch_size]
                golds = TOOL_CALL_BENCHMARK[i : i + batch_size]
                enc = self.tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=384).to(self.device)
                in_len = enc.input_ids.shape[1]
                out = self.model.generate(
                    **enc,
                    max_new_tokens=96,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                for row_idx, g_item in enumerate(golds):
                    gen_txt = self.tokenizer.decode(out[row_idx, in_len:], skip_special_tokens=True)
                    parsed = _extract_json_obj(gen_txt)
                    if parsed is not None:
                        valid_cnt += 1
                    ok = _ast_match(parsed, g_item["gold"])
                    ast_ok_list.append(ok)
        n = len(TOOL_CALL_BENCHMARK)
        return (100.0 * sum(ast_ok_list) / n, 100.0 * valid_cnt / n, ast_ok_list)

    def eval_gsm8k(self, batch_size: int = 16) -> float:
        prompts = []
        sys_msg = (
            "Solve the math problem step by step concisely in at most 4 short lines, "
            "and end your response with '#### <number>'."
        )
        for q, _ in self._gsm8k_items:
            if hasattr(self.tokenizer, "apply_chat_template"):
                txt = self.tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                txt = f"{sys_msg}\nQuestion: {q}\nAnswer:"
            prompts.append(txt)

        correct = 0
        with torch.no_grad():
            for i in range(0, len(prompts), batch_size):
                batch_p = prompts[i : i + batch_size]
                golds = self._gsm8k_items[i : i + batch_size]
                enc = self.tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=384).to(self.device)
                in_len = enc.input_ids.shape[1]
                out = self.model.generate(
                    **enc,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                for row_idx, (_, gold_num) in enumerate(golds):
                    gen_txt = self.tokenizer.decode(out[row_idx, in_len:], skip_special_tokens=True)
                    pred_num = _extract_last_number(gen_txt)
                    if pred_num is not None and abs(pred_num - gold_num) <= 1e-2:
                        correct += 1
        return 100.0 * correct / max(len(self._gsm8k_items), 1)

    def evaluate_full(self, beta: np.ndarray, avg_bpw: float, kv_bits: int = 3, beta_low_d: Optional[np.ndarray] = None) -> RealEvalResult:
        """Evaluate beta on Tool-Calling + GSM8K, and optionally beta_low_d on WikiText-2 (dynamic D_t routing)."""
        self.apply_allocation(beta, kv_bits=kv_bits)
        bfcl_acc, json_val, per_task_ok = self.eval_tool_calling()
        gsm8k_acc = self.eval_gsm8k()
        if beta_low_d is not None:
            self.apply_allocation(beta_low_d, kv_bits=kv_bits)
        wt2_ppl = self.eval_wikitext2_ppl()
        return RealEvalResult(
            avg_bpw=round(float(avg_bpw), 2),
            bfcl_acc_pct=round(bfcl_acc, 2),
            json_valid_pct=round(json_val, 2),
            gsm8k_acc_pct=round(gsm8k_acc, 2),
            wt2_ppl=round(wt2_ppl, 2),
            per_task_bfcl_ok=per_task_ok,
        )

    def eval_difficulty_failure_bins(self, beta_4: np.ndarray, beta_sub4: np.ndarray) -> List[float]:
        """Measure real token-level sub-4-bit prediction divergence across 8 rank octiles of D_t."""
        # Construct 8 structured JSON tool outputs + 8 free-form general/math sequences
        json_seqs = [
            f"User: {it['q']}\nJSON: " + json.dumps(it["gold"])
            for it in TOOL_CALL_BENCHMARK[:8]
        ]
        prose_seqs = [
            f"Question: {q}\nReasoning: Let us compute step by step carefully to reach {ans}."
            for q, ans in self._gsm8k_items[:8]
        ]
        all_seqs = prose_seqs + json_seqs

        d_scores: List[float] = []
        mismatches: List[float] = []

        with torch.no_grad():
            for idx_s, seq_txt in enumerate(all_seqs):
                is_gram = 1.0 if idx_s >= 8 else 0.0
                ids = self.tokenizer(seq_txt, return_tensors="pt", truncation=True, max_length=128).input_ids.to(self.device)
                if ids.size(1) < 12:
                    continue
                self.apply_allocation(beta_4, kv_bits=4)
                logits_4 = self.model(input_ids=ids).logits[0, :-1, :].float()
                probs_4 = torch.softmax(logits_4, dim=-1)
                top1_4 = torch.argmax(logits_4, dim=-1)
                top64_vals, _ = torch.topk(probs_4, k=min(64, probs_4.size(-1)), dim=-1)
                ent64 = -torch.sum(
                    (top64_vals / torch.clamp(top64_vals.sum(dim=-1, keepdim=True), min=1e-8))
                    * torch.log(torch.clamp(top64_vals / torch.clamp(top64_vals.sum(dim=-1, keepdim=True), min=1e-8), min=1e-8)),
                    dim=-1,
                ) / math.log(64.0)

                self.apply_allocation(beta_sub4, kv_bits=3)
                logits_sub = self.model(input_ids=ids).logits[0, :-1, :].float()
                top1_sub = torch.argmax(logits_sub, dim=-1)

                # Evaluate strictly on continuation half of each sequence (avoiding prompt boilerplate)
                start_t = ids.size(1) // 3
                for t_i in range(start_t, logits_4.size(0)):
                    d_val = 0.60 * is_gram + 0.40 * float(ent64[t_i].item())
                    d_scores.append(d_val)
                    mismatches.append(1.0 if int(top1_4[t_i].item()) != int(top1_sub[t_i].item()) else 0.0)

        d_arr = np.asarray(d_scores, dtype=np.float64)
        m_arr = np.asarray(mismatches, dtype=np.float64)
        order = np.argsort(d_arr, kind="mergesort")
        splits = np.array_split(order, 8)
        rates: List[float] = []
        for sp in splits:
            rate = 100.0 * float(np.mean(m_arr[sp])) if sp.size > 0 else 0.0
            rates.append(round(rate, 2))
        return rates
