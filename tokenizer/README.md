# tokenizer

Everything between text and token ids for DeepSeek-V4.1-Flash-1214, in Blood with no dependencies: BPE, chat template, streaming decoder and sampler.

| File | Does |
|---|---|
| bpe.blood | loads tokenizer.json, encodes text |
| unicode_classes.blood | character classes for the pre-tokenizer (generated) |
| chat_template.blood | OpenAI chat request to prompt ids |
| stream_decoder.blood | ids back to text, one token at a time |
| sampler.blood | greedy, temperature, top-k, top-p, loop detection |
| capi.blood | C ABI |
| main.blood | command line: encode, chat, verify, bench |

## Use

    let t = Tokenizer.open(DEFAULT_TOKENIZER)?             // once; threads can share it
    let ids = ChatRequest.parse(body)?.render()?.encode(t)  // body of /v1/chat/completions
    let out = StreamDecoder.chat(t, ids)
    let pick = Sampler.new(SamplingParams { temperature: 0.7, top_p: 0.95 }, seed, t.len())?

    // per generated token
    let id = pick.sample(logits) ?? return
    let channel = out.channel()          // .Reasoning until </think>, then .Content
    let event = out.push(t, id)          // .Text, .ThinkStart, .ThinkEnd or .Stop
    send(channel, out.text())            // whole characters only, may be empty

StreamDecoder.push and Sampler.sample never allocate; @budget(max_heap_allocs: 0) enforces it.

Another Blood package needs a workspace.blood above both packages. Move each package's toolchain line into it, then depend on this one with:

    Dep { name: "dstok", source: .Path { path: "../tokenizer" }, caps: [.Env, .Fs, .Stdio], allow_ffi: true }

From C, build libdstok.so and dstok.h:

    blood build . --emit cdylib --emit-header build/dstok.h -o build/libdstok.so

## Behaviour worth knowing

- **Special tokens in user text stay text.** Chat rendering follows encoding/encoding.py in the model repository, which keeps control tokens apart from message text. Rendering to a string and encoding that would let a user forge an assistant turn. Tokenizer.encode does recognise special tokens, as the Hugging Face tokenizer does; use encode_plain for text you did not write.
- **Thinking is on by default**, as in the model's own template. "reasoning_effort": "none" turns it off.
- **Not supported:** images, the namespace field of tools, and response_format. The first two are refused with an error; response_format is ignored.
- **Tool calls in replies** come out as the model wrote them. Nothing here parses them back into tool_calls.
- **Another model's tokenizer.json is refused**: the pre-tokenizer is compiled in, so its regexes must match.

## Checks

    blood check . && blood test .          # needs the checkpoint's tokenizer.json
    blood test . --skip-tag model          # without it
    blood build dstok.main --release -o build/dstok
    build/dstok --bench FILE

fixtures/ holds reference output: encode.json and decode.json from Hugging Face tokenizers 0.22.1, chat.json from encoding/encoding.py.
