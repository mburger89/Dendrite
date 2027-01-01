#pragma once
// Stand-in for llama.cpp's log.h: its logging changes nothing, so it is dropped. The arguments stay compiled, so that
// what only a log line uses raises no warning.
template <typename... Args> inline void llama_copying_log(const Args &...) {}

#define LOG_DBG(...) do { if (false) llama_copying_log(__VA_ARGS__); } while (0)
#define LOG_INF(...) do { if (false) llama_copying_log(__VA_ARGS__); } while (0)
