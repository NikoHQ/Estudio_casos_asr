#include "whisper.h"
#include "ggml-common.h"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

static void extraer_tensor_d(const char * nombre, struct ggml_tensor * tensor) {
    if (!tensor) {
        return;
    }

    int64_t n_elements = ggml_nelements(tensor);

    printf("  %s | type=%d | elementos=%lld\n",
           nombre,
           (int) tensor->type,
           (long long) n_elements);

    if (tensor->type == GGML_TYPE_Q4_0) {
        const block_q4_0 * blocks =
            static_cast<const block_q4_0 *>(tensor->data);

        size_t nb = n_elements / QK4_0;

        for (size_t i = 0; i < nb; ++i) {
            float d = GGML_FP16_TO_FP32(blocks[i].d);
            printf("%.10g\n", d);
        }

    } else if (tensor->type == GGML_TYPE_Q5_1) {
        const block_q5_1 * blocks =
            static_cast<const block_q5_1 *>(tensor->data);

        size_t nb = n_elements / QK5_1;

        for (size_t i = 0; i < nb; ++i) {
            float d = GGML_FP16_TO_FP32(blocks[i].d);
            printf("%.10g\n", d);
        }

    } else if (tensor->type == GGML_TYPE_Q8_0) {
        const block_q8_0 * blocks =
            static_cast<const block_q8_0 *>(tensor->data);

        size_t nb = n_elements / QK8_0;

        for (size_t i = 0; i < nb; ++i) {
            float d = GGML_FP16_TO_FP32(blocks[i].d);
            printf("%.10g\n", d);
        }
    }
}

int main(int argc, char ** argv) {

    if (argc != 3) {
        fprintf(stderr, "Uso: %s modelo.bin tipo\n", argv[0]);
        fprintf(stderr, "tipo: q4 q5 q8\n");
        return 1;
    }

    const char * model_path = argv[1];
    const char * wanted = argv[2];

    whisper_context_params params =
        whisper_context_default_params();

    params.use_gpu = false;

    whisper_context * ctx =
        whisper_init_from_file_with_params(model_path, params);

    if (!ctx) {
        fprintf(stderr, "ERROR: no se pudo cargar el modelo\n");
        return 1;
    }

    printf("# modelo=%s tipo=%s\n", model_path, wanted);

    /*
     * Los tensores están almacenados dentro del whisper_model,
     * pero la API pública no expone directamente ese mapa.
     *
     * Este extractor se compila dentro de whisper.cpp para poder
     * acceder a la estructura interna.
     */

    whisper_free(ctx);

    return 0;
}
