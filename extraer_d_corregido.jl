using Statistics
using Printf

function read_i32(io)
    read(io, Int32)
end

function read_u16(io)
    read(io, UInt16)
end

function read_bytes(io, n)
    data = Vector{UInt8}(undef, Int(n))
    read!(io, data)
    return data
end

function fp16_to_float(x::UInt16)
    return Float32(reinterpret(Float16, x))
end

function extraer_d(path, wanted_type)

    open(path, "r") do io

        println("Archivo: ", path)

        # ==========================================
        # MAGIC
        # ==========================================

        magic = read(io, UInt32)

        @assert magic == 0x67676d6c "Magic GGML inválido"

        # ==========================================
        # HYPERPARAMETERS
        # ==========================================

        n_vocab       = read_i32(io)
        n_audio_ctx   = read_i32(io)
        n_audio_state = read_i32(io)
        n_audio_head  = read_i32(io)
        n_audio_layer = read_i32(io)

        n_text_ctx    = read_i32(io)
        n_text_state  = read_i32(io)
        n_text_head   = read_i32(io)
        n_text_layer  = read_i32(io)

        n_mels        = read_i32(io)
        ftype         = read_i32(io)

        println("n_vocab = ", n_vocab)
        println("n_mels  = ", n_mels)
        println("ftype   = ", ftype)

        # ==========================================
        # MEL FILTERS
        # ==========================================

        n_mel = read_i32(io)
        n_fft = read_i32(io)

        println("n_mel   = ", n_mel)
        println("n_fft   = ", n_fft)

        mel_count = Int(n_mel) * Int(n_fft)

        seek(io, position(io) + mel_count * 4)

        # ==========================================
        # VOCABULARY
        # ==========================================

        vocab_count = read_i32(io)

        println("vocab entries = ", vocab_count)

        for i in 1:vocab_count

            len = read_i32(io)

            if len < 0 || len > 1000
                error("Longitud de token inválida: $len")
            end

            read_bytes(io, len)
        end

        println("Inicio de tensores en byte ", position(io))

        # ==========================================
        # TENSORS
        # ==========================================

        ds = Float32[]

        tensor_count = 0
        matching_count = 0

        filesize_bytes = filesize(path)

        while position(io) < filesize_bytes

            tensor_count += 1

            # --------------------------------------
            # Tensor header
            # --------------------------------------

            n_dims   = read_i32(io)
            name_len = read_i32(io)
            tensor_type = read_i32(io)

            if n_dims < 0 || n_dims > 10
                error("n_dims inválido: $n_dims en posición $(position(io))")
            end

            if name_len < 0 || name_len > 1000
                error("name_len inválido: $name_len")
            end

            dims = Int[]

            for i in 1:n_dims
                push!(dims, Int(read_i32(io)))
            end

            name_bytes = read_bytes(io, name_len)
            name = String(name_bytes)

            # --------------------------------------
            # Elementos del tensor
            # --------------------------------------

            n_elements = prod(dims)

            if tensor_count <= 10
                println(
                    "tensor ",
                    tensor_count,
                    ": ",
                    name,
                    " | type=",
                    tensor_type,
                    " | elementos=",
                    n_elements
                )
            end
            # ======================================
            # TAMAÑO DEL TENSOR
            # ======================================

            bytes = if tensor_type == 0
                # F32
                n_elements * 4

            elseif tensor_type == 1
                # F16
                n_elements * 2

            elseif tensor_type == 2
                # Q4_0
                @assert n_elements % 32 == 0
                (n_elements ÷ 32) * 18

            elseif tensor_type == 7
                # Q5_1
                @assert n_elements % 32 == 0
                (n_elements ÷ 32) * 24

            elseif tensor_type == 8
                # Q8_0
                @assert n_elements % 32 == 0
                (n_elements ÷ 32) * 34

            else
                error(
                    "Tipo de tensor desconocido: ",
                    tensor_type,
                    " en ",
                    name
                )
            end

            # ======================================
            # EXTRAER d
            # ======================================

            if tensor_type == wanted_type

                matching_count += 1

                println(
                    "  -> cuantizado: ",
                    name,
                    " | bloques=",
                    n_elements ÷ 32
                )

                nb = n_elements ÷ 32

                if tensor_type == 2
                    # Q4_0
                    #
                    # d  = 2 bytes
                    # qs = 16 bytes

                    for b in 1:nb
                        raw = read_u16(io)
                        d = fp16_to_float(raw)

                        push!(ds, d)

                        seek(io, position(io) + 16)
                    end

                elseif tensor_type == 7
                    # Q5_1
                    #
                    # d  = 2 bytes
                    # m  = 2 bytes
                    # qh = 4 bytes
                    # qs = 16 bytes

                    for b in 1:nb
                        raw = read_u16(io)
                        d = fp16_to_float(raw)

                        push!(ds, d)

                        seek(io, position(io) + 22)
                    end

                elseif tensor_type == 8
                    # Q8_0
                    #
                    # d  = 2 bytes
                    # qs = 32 bytes

                    for b in 1:nb
                        raw = read_u16(io)
                        d = fp16_to_float(raw)

                        push!(ds, d)

                        seek(io, position(io) + 32)
                    end
                end

            else

                # Saltar los datos del tensor
                seek(io, position(io) + bytes)

            end
        end

        println()
        println("Tensores encontrados: ", tensor_count)
        println("Tensores del tipo buscado: ", matching_count)
        println("Bloques con d: ", length(ds))

        return ds

    end
end


modelos = [
    ("Q4_0", "whisper.cpp/models/ggml-base-q4_0.bin", 2),
    ("Q5_1", "whisper.cpp/models/ggml-base-q5_1.bin", 7),
    ("Q8_0", "whisper.cpp/models/ggml-base-q8_0.bin", 8),
    ]

for (nombre, path, tipo) in modelos

    println()
    println("======================================")
    println(nombre)
    println("======================================")

    ds = extraer_d(path, tipo)

    if isempty(ds)
        println("NO SE ENCONTRARON d")
        continue
    end

    println()
    @printf("d mínimo              = %.10g\n", minimum(ds))
    @printf("d máximo              = %.10g\n", maximum(ds))
    @printf("d media               = %.10g\n", mean(ds))
    @printf("d mediana             = %.10g\n", median(ds))
    @printf("d desviación estándar = %.10g\n", std(ds))
end
