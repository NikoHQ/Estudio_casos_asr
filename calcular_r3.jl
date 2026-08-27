#!/usr/bin/env julia

# Evaluación R3:
# Compara las salidas de traducción de Ollama contra
# la referencia humana translations/*_ref.txt.
#
# C1 = referencia ASR -> Llama Q4_0
# C2 = Whisper Base -> Llama Q4_0
# C3 = Whisper Q4_0 -> Llama Q4_0

function char_ngrams(s::AbstractString, n::Int)
    chars = collect(s)
    counts = Dict{String,Int}()

    if length(chars) < n
        return counts
    end

    for i in 1:(length(chars) - n + 1)
        g = String(chars[i:i+n-1])
        counts[g] = get(counts, g, 0) + 1
    end

    return counts
end

function chrf(reference::AbstractString,
              hypothesis::AbstractString;
              max_n::Int=6,
              beta::Float64=2.0)

    precisions = Float64[]
    recalls = Float64[]

    for n in 1:max_n
        ref_ng = char_ngrams(reference, n)
        hyp_ng = char_ngrams(hypothesis, n)

        ref_total = sum(values(ref_ng); init=0)
        hyp_total = sum(values(hyp_ng); init=0)

        (ref_total == 0 || hyp_total == 0) && continue

        matched = sum(
            min(c, get(ref_ng, g, 0))
            for (g, c) in hyp_ng;
            init=0
        )

        push!(precisions, matched / hyp_total)
        push!(recalls, matched / ref_total)
    end

    isempty(precisions) && return 0.0

    p = sum(precisions) / length(precisions)
    r = sum(recalls) / length(recalls)

    (p + r) == 0 && return 0.0

    return 100 * (1 + beta^2) * p * r / (beta^2 * p + r)
end

function read_clean(path)
    text = strip(read(path, String))

    # Las referencias manuales están guardadas entre comillas.
    if length(text) >= 2 && first(text) == '"' && last(text) == '"'
        text = text[2:end-1]
    end

    return text
end

const HUMAN_DIR = "translations"

const C1_DIR = "translations"
const C2_DIR = "resultados/r3/llama_q4/whisper_base"
const C3_DIR = "resultados/r3/llama_q4/whisper_q4_0"

scores_c1 = Float64[]
scores_c2 = Float64[]
scores_c3 = Float64[]

println()
println("R3 - Evaluación contra referencia humana")
println()
println(rpad("Archivo", 12),
        rpad("C1 LLM ref", 15),
        rpad("C2 Base+LLM", 15),
        rpad("C3 Q4+LLM", 15))
println("-"^57)

for i in 1:10

    base = "test$i"

    human_file = joinpath(HUMAN_DIR, base * "_ref.txt")

    c1_file = joinpath(C1_DIR, base * "_llm_ref.txt")
    c2_file = joinpath(C2_DIR, base * "_llm_hyp.txt")
    c3_file = joinpath(C3_DIR, base * "_llm_hyp.txt")

    human = read_clean(human_file)
    c1 = read_clean(c1_file)
    c2 = read_clean(c2_file)
    c3 = read_clean(c3_file)

    s1 = chrf(human, c1)
    s2 = chrf(human, c2)
    s3 = chrf(human, c3)

    push!(scores_c1, s1)
    push!(scores_c2, s2)
    push!(scores_c3, s3)

    println(
        rpad(base, 12),
        rpad(string(round(s1; digits=2)), 15),
        rpad(string(round(s2; digits=2)), 15),
        rpad(string(round(s3; digits=2)), 15)
    )
end

mean_c1 = sum(scores_c1) / length(scores_c1)
mean_c2 = sum(scores_c2) / length(scores_c2)
mean_c3 = sum(scores_c3) / length(scores_c3)

error_c1 = 1 - mean_c1 / 100
error_c2 = 1 - mean_c2 / 100
error_c3 = 1 - mean_c3 / 100

println("-"^57)
println("chrF promedio")
println("C1 LLM ref:   ", round(mean_c1; digits=2))
println("C2 Base+LLM:  ", round(mean_c2; digits=2))
println("C3 Q4+LLM:    ", round(mean_c3; digits=2))

println()
println("Error E = 1 - chrF/100")
println("E1 LLM aislado:  ", round(error_c1; digits=4))
println("E2 Base+LLM:     ", round(error_c2; digits=4))
println("E3 Q4+LLM:      ", round(error_c3; digits=4))

println()
println("Diferencia E2 - E1: ", round(error_c2 - error_c1; digits=4))
println("Diferencia E3 - E1: ", round(error_c3 - error_c1; digits=4))
println("Diferencia E3 - E2: ", round(error_c3 - error_c2; digits=4))
