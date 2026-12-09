#include "arg.h"
#include "log.h"
#include "server-context.h"

#include <chrono>
#include <clocale>
#include <csignal>
#include <thread>

static volatile std::sig_atomic_t stopping = 0;

static void request_stop(int) {
    stopping = 1;
}

static int serve(common_params & params) {
    server_context model;
    server_routes routes(params, model);
    server_http_context http;
    if (!http.init(params)) {
        return 1;
    }

    http.get ("/health",              routes.get_health);
    http.get ("/v1/health",           routes.get_health);
    http.get ("/props",               routes.get_props);
    http.get ("/models",              routes.get_models);
    http.get ("/v1/models",           routes.get_models);
    http.post("/completion",          routes.post_completions);
    http.post("/completions",         routes.post_completions);
    http.post("/v1/completions",      routes.post_completions_oai);
    http.post("/chat/completions",    routes.post_chat_completions);
    http.post("/v1/chat/completions", routes.post_chat_completions);
    http.post("/tokenize",            routes.post_tokenize);
    http.post("/detokenize",          routes.post_detokenize);
    http.post("/apply-template",      routes.post_apply_template);

    if (!http.start()) {
        return 1;
    }
    const bool loaded = model.load_model(params);
    if (loaded) {
        routes.update_meta(model);
        std::thread inference([&model] { model.start_loop(); });
        http.is_ready.store(true);
        SRV_INF("listening on %s\n", http.listening_address.c_str());
        while (!stopping) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        http.stop();
        http.thread.join();
        model.terminate();
        inference.join();
    } else {
        http.stop();
        http.thread.join();
    }
    return loaded ? 0 : 1;
}

static int run_server(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_init();
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    if (params.model.path.empty()) {
        SRV_ERR("%s\n", "a model is required");
        return 1;
    }
    if (params.n_parallel < 0) {
        params.n_parallel = params.speculative.has_self() ? 1 : 4;
        params.kv_unified = true;
    }
    if (params.speculative.has_self() && !(params.sampling.user_sampling_config & COMMON_PARAMS_SAMPLING_CONFIG_TEMP)) {
        params.sampling.temp = 0.0f;
        params.sampling.user_sampling_config |= COMMON_PARAMS_SAMPLING_CONFIG_TEMP;
    }
    llama_backend_init();
    llama_numa_init(params.numa);
    std::signal(SIGINT, request_stop);
    std::signal(SIGTERM, request_stop);
    const int result = serve(params);
    llama_backend_free();
    return result;
}

int main(int argc, char ** argv) {
    const int status = run_server(argc, argv);
    // Drain startup errors before the Windows runtime tears down the logger thread.
    common_log_pause(common_log_main());
    return status;
}
