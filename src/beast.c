/*
 * beast — headless agent CLI (C, libc/POSIX only, no dependencies)
 *
 * OpenCode-like non-TUI client for the modded llama.cpp beast server:
 *   POST {base}/chat/completions   OpenAI streaming + native tool calls
 *   GET  {tools}                   dynamic tool definitions (builtins+addons)
 *   POST {tools}                   {"tool": name, "params": {...}} execution
 *   GET  {root}/health             readiness
 *
 * REPL on a TTY, one-shot/piped otherwise. Write-permission tools ask
 * for confirmation unless --yolo. --readonly hides write tools from the
 * model. --json prints a machine-readable result. --start-server spawns
 * the known beast server when unreachable.
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
/* genesis s8s8s90 verified */
#include <signal.h>
#include <stddef.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define VERSION "1.0.0"
#define DEFAULT_BASE_URL "http://127.0.0.1:8080/v1"
#define DEFAULT_MODEL "gemma4-beast"
#define DEFAULT_SERVER_BIN "/home/eeee/llama.cpp-mod/build/bin/llama-server"
#define DEFAULT_MODEL_GGUF "/home/eeee/models/gemma-4.gguf"
#define DEFAULT_ADDONS_DIR "/home/eeee/llama.cpp-mod/addons"
#define RESULT_MAX 12000

/* ------------------------------------------------------------------ */
/* small utilities                                                  */

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) { fputs("beast: out of memory\n", stderr); exit(1); }
    return p;
}
static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) { fputs("beast: out of memory\n", stderr); exit(1); }
    return q;
}
static char *xstrdup(const char *s) {
    char *p = strdup(s ? s : "");
    if (!p) { fputs("beast: out of memory\n", stderr); exit(1); }
    return p;
}
static char *xstrndup(const char *s, size_t n) {
    char *p = strndup(s, n);
    if (!p) { fputs("beast: out of memory\n", stderr); exit(1); }
    return p;
}

typedef struct { char *s; size_t len, cap; } StrBuf;
static void sb_init(StrBuf *b) { b->cap = 256; b->len = 0; b->s = xmalloc(b->cap); b->s[0] = 0; }
static void sb_need(StrBuf *b, size_t extra) {
    if (b->len + extra + 1 > b->cap) {
        while (b->len + extra + 1 > b->cap) b->cap *= 2;
        b->s = xrealloc(b->s, b->cap);
    }
}
static void sb_putsn(StrBuf *b, const char *s, size_t n) {
    sb_need(b, n); memcpy(b->s + b->len, s, n); b->len += n; b->s[b->len] = 0;
}
static void sb_puts(StrBuf *b, const char *s) { sb_putsn(b, s, strlen(s)); }
static void sb_putc(StrBuf *b, char c) { sb_putsn(b, &c, 1); }
static void sb_printf(StrBuf *b, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    char *tmp = NULL;
    if (vasprintf(&tmp, fmt, ap) < 0) { va_end(ap); return; }
    va_end(ap);
    sb_puts(b, tmp); free(tmp);
}
static void sb_free(StrBuf *b) { free(b->s); b->s = NULL; b->len = b->cap = 0; }

/* append s as a quoted, escaped JSON string */
static void sb_json_string(StrBuf *b, const char *s) {
    sb_putc(b, '"');
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
            case '"': sb_puts(b, "\\\""); break;
            case '\\': sb_puts(b, "\\\\"); break;
            case '\n': sb_puts(b, "\\n"); break;
            case '\r': sb_puts(b, "\\r"); break;
            case '\t': sb_puts(b, "\\t"); break;
            case '\b': sb_puts(b, "\\b"); break;
            case '\f': sb_puts(b, "\\f"); break;
            default:
                if (*p < 0x20) sb_printf(b, "\\u%04x", *p);
                else sb_putc(b, (char)*p);
        }
    }
    sb_putc(b, '"');
}
static char *json_quote(const char *s) {
    StrBuf b; sb_init(&b); sb_json_string(&b, s); return b.s;
}

/* decode a JSON string at p (points at '"'); returns malloc'd text,
   *endOut set past closing quote. Invalid input -> empty string. */
static unsigned parse_hex4(const char *p) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i]; v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else break;
    }
    return v;
}
static void sb_put_utf8(StrBuf *b, unsigned cp) {
    if (cp < 0x80) sb_putc(b, (char)cp);
    else if (cp < 0x800) { sb_putc(b, (char)(0xC0 | (cp >> 6))); sb_putc(b, (char)(0x80 | (cp & 0x3F))); }
    else if (cp < 0x10000) { sb_putc(b, (char)(0xE0 | (cp >> 12))); sb_putc(b, (char)(0x80 | ((cp >> 6) & 0x3F))); sb_putc(b, (char)(0x80 | (cp & 0x3F))); }
    else { sb_putc(b, (char)(0xF0 | (cp >> 18))); sb_putc(b, (char)(0x80 | ((cp >> 12) & 0x3F))); sb_putc(b, (char)(0x80 | ((cp >> 6) & 0x3F))); sb_putc(b, (char)(0x80 | (cp & 0x3F))); }
}
static char *json_parse_string(const char *p, const char **endOut) {
    StrBuf b; sb_init(&b);
    if (!p || *p != '"') { if (endOut) *endOut = p; return b.s; }
    p++;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case 'n': sb_putc(&b, '\n'); break;
                case 't': sb_putc(&b, '\t'); break;
                case 'r': sb_putc(&b, '\r'); break;
                case 'b': sb_putc(&b, '\b'); break;
                case 'f': sb_putc(&b, '\f'); break;
                case '/': sb_putc(&b, '/'); break;
                case '\\': sb_putc(&b, '\\'); break;
                case '"': sb_putc(&b, '"'); break;
                case 'u': {
                    unsigned cp = parse_hex4(p + 1);
                    p += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && p[1] == '\\' && p[2] == 'u') {
                        unsigned lo = parse_hex4(p + 3);
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            p += 6;
                        }
                    }
                    sb_put_utf8(&b, cp);
                    break;
                }
                default: sb_putc(&b, *p); break;
            }
            p++;
        } else {
            sb_putc(&b, *p++);
        }
    }
    if (*p == '"') p++;
    if (endOut) *endOut = p;
    return b.s;
}
static const char *skip_ws(const char *p) { while (*p && isspace((unsigned char)*p)) p++; return p; }

/* find "key" : "value" (string value) at/after `from`; malloc'd or NULL */
static char *find_str_value(const char *from, const char *key) {
    char pat[128]; snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(from, pat);
    if (!p) return NULL;
    p = skip_ws(p + strlen(pat));
    if (*p != ':') return NULL;
    p = skip_ws(p + 1);
    if (*p != '"') return NULL;
    return json_parse_string(p, NULL);
}
/* find "key":number */
static bool find_int_value(const char *from, const char *key, long *out) {
    char pat[128]; snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(from, pat);
    if (!p) return false;
    p = skip_ws(p + strlen(pat));
    if (*p != ':') return false;
    p = skip_ws(p + 1);
    char *end = NULL;
    long v = strtol(p, &end, 10);
    if (end == p) return false;
    *out = v; return true;
}
static bool parse_double_after(const char *from, const char *key, double *out) {
    const char *p = strstr(from, key);
    if (!p) return false;
    p = skip_ws(p + strlen(key));
    if (*p == ':') p = skip_ws(p + 1);
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) return false;
    *out = v; return true;
}
/* extract balanced {...} object starting at p (at '{'), malloc'd */
static char *extract_object(const char *p) {
    if (!p || *p != '{') return NULL;
    int depth = 0; bool in_str = false, esc = false;
    const char *q = p;
    for (; *q; q++) {
        char c = *q;
        if (esc) { esc = false; continue; }
        if (c == '\\' && in_str) { esc = true; continue; }
        if (c == '"') { in_str = !in_str; continue; }
        if (in_str) continue;
        if (c == '{') depth++;
        else if (c == '}') { depth--; if (depth == 0) return xstrndup(p, (size_t)(q - p) + 1); }
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* URL + HTTP                                                         */

typedef struct { char host[256]; int port; char prefix[256]; } Url;
static bool g_http_quiet = false;

static bool parse_url(const char *url, Url *u) {
    memset(u, 0, sizeof *u);
    u->port = 80;
    const char *p = strstr(url, "://");
    if (!p) return false;
    p += 3;
    const char *slash = strchr(p, '/');
    const char *hend = slash ? slash : p + strlen(p);
    const char *colon = NULL;
    for (const char *q = p; q < hend; q++) if (*q == ':') colon = q;
    if (colon) {
        size_t hl = (size_t)(colon - p);
        if (hl >= sizeof u->host) hl = sizeof u->host - 1;
        memcpy(u->host, p, hl); u->host[hl] = 0;
        u->port = atoi(colon + 1);
    } else {
        size_t hl = (size_t)(hend - p);
        if (hl >= sizeof u->host) hl = sizeof u->host - 1;
        memcpy(u->host, p, hl); u->host[hl] = 0;
    }
    if (slash) {
        size_t pl = strlen(slash);
        while (pl > 1 && slash[pl - 1] == '/') pl--;
        if (pl >= sizeof u->prefix) pl = sizeof u->prefix - 1;
        memcpy(u->prefix, slash, pl); u->prefix[pl] = 0;
        if (pl == 1 && slash[0] == '/') u->prefix[0] = 0;
    }
    return u->host[0] != 0;
}

static int tcp_connect(const Url *u) {
    char portstr[16]; snprintf(portstr, sizeof portstr, "%d", u->port);
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(u->host, portstr, &hints, &res) != 0) return -1;
    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(fd); fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

static bool send_all(int fd, const char *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(fd, data + off, len - off, 0);
        if (n <= 0) return false;
        off += (size_t)n;
    }
    return true;
}

/* full request, returns body (headers stripped) or NULL on failure */
static char *http_request(const Url *u, const char *method, const char *path,
                          const char *body) {
    int fd = tcp_connect(u);
    if (fd < 0) return NULL;
    struct timeval tv = { .tv_sec = 660 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    StrBuf req; sb_init(&req);
    sb_printf(&req, "%s %s HTTP/1.1\r\nHost: %s:%d\r\nConnection: close\r\nAccept: application/json\r\n",
              method, path, u->host, u->port);
    if (body) sb_printf(&req, "Content-Type: application/json\r\nContent-Length: %zu\r\n", strlen(body));
    sb_puts(&req, "\r\n");
    if (body) sb_puts(&req, body);
    bool ok = send_all(fd, req.s, req.len);
    sb_free(&req);
    if (!ok) { close(fd); return NULL; }
    StrBuf resp; sb_init(&resp);
    char buf[8192]; ssize_t n;
    while ((n = recv(fd, buf, sizeof buf, 0)) > 0) sb_putsn(&resp, buf, (size_t)n);
    close(fd);
    char *hdr_end = strstr(resp.s, "\r\n\r\n");
    if (!hdr_end) { sb_free(&resp); return NULL; }
    /* status check */
    long status = 0;
    sscanf(resp.s, "HTTP/%*s %ld", &status);
    char *out = xstrdup(hdr_end + 4);
    sb_free(&resp);
    if (status >= 400) {
        if (!g_http_quiet) fprintf(stderr, "[beast] HTTP %ld from %s %s: %.300s\n", status, method, path, out);
        free(out);
        return NULL;
    }
    return out;
}

/* SSE streaming POST: callback per data: payload line (without "data:") */
typedef void (*line_cb)(const char *data, void *ctx);
static bool http_post_stream(const Url *u, const char *path, const char *body, line_cb cb, void *ctx) {
    int fd = tcp_connect(u);
    if (fd < 0) return false;
    struct timeval tv = { .tv_sec = 660 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    StrBuf req; sb_init(&req);
    sb_printf(&req, "POST %s HTTP/1.1\r\nHost: %s:%d\r\nConnection: close\r\n"
                    "Content-Type: application/json\r\nAccept: text/event-stream, application/json\r\n"
                    "Content-Length: %zu\r\n\r\n", path, u->host, u->port, strlen(body));
    sb_puts(&req, body);
    bool ok = send_all(fd, req.s, req.len);
    sb_free(&req);
    if (!ok) { close(fd); return false; }
    StrBuf buf; sb_init(&buf);
    bool in_headers = true;
    char chunk[8192]; ssize_t n;
    while ((n = recv(fd, chunk, sizeof chunk, 0)) > 0) {
        if (in_headers) {
            /* skip until blank line */
            sb_putsn(&buf, chunk, (size_t)n);
            char *he = strstr(buf.s, "\r\n\r\n");
            if (!he) continue;
            /* status check */
            long status = 0; sscanf(buf.s, "HTTP/%*s %ld", &status);
            size_t rest = buf.len - (size_t)(he + 4 - buf.s);
            char *tail = xstrndup(he + 4, rest);
            sb_free(&buf); sb_init(&buf); sb_puts(&buf, tail); free(tail);
            if (status >= 400) {
                fprintf(stderr, "[beast] HTTP %ld from %s\n", status, path);
                close(fd); sb_free(&buf); return false;
            }
            in_headers = false;
            continue;
        }
        sb_putsn(&buf, chunk, (size_t)n);
        /* process complete lines */
        char *cursor = buf.s;
        char *nl;
        size_t consumed = 0;
        while ((nl = strchr(cursor, '\n')) != NULL) {
            size_t linelen = (size_t)(nl - cursor);
            char *line = xstrndup(cursor, linelen);
            char *t = line + strlen(line);
            while (t > line && (t[-1] == '\r' || t[-1] == ' ')) *--t = 0;
            if (strncmp(line, "data:", 5) == 0) {
                const char *data = skip_ws(line + 5);
                cb(data, ctx);
            }
            free(line);
            consumed = (size_t)(nl - buf.s) + 1;
            cursor = buf.s + consumed;
            if (consumed >= buf.len) break;
        }
        if (consumed > 0 && consumed < buf.len) {
            char *rest = xstrndup(buf.s + consumed, buf.len - consumed);
            sb_free(&buf); sb_init(&buf); sb_puts(&buf, rest); free(rest);
        } else if (consumed >= buf.len && buf.len > 0) {
            // all consumed; keep buffer object but empty it
            buf.len = 0; if (buf.s) buf.s[0] = 0;
        }
    }
    close(fd);
    sb_free(&buf);
    return true;
}

/* ------------------------------------------------------------------ */
/* config + tools registry                                            */

typedef struct {
    char *base_url;
    char *tools_url_str;
    char *model;
    char *preset;
    char *system;
    double temperature;
    int max_tokens;
    int max_steps;
    char *cwd;
    bool yolo, readonly, no_tools, no_stream, json_mode, show_thinking;
    bool no_root, resume;
    bool via_hf;
    char *hf_url;
    int genesis_steps;
    char *genesis_name;
    bool start_server;
    char *server_cmd;
    bool skip_health;
} Config;

typedef struct { char *name; bool write; char *type; char *definition; } ToolDef;
static ToolDef *g_tools = NULL;
static size_t g_ntools = 0;

static Url g_base, g_tools_url;
static bool g_color = false;

static const char *c_dim(const char *s) { (void)s; return "\033[2m"; }
static const char *c_off(void) { return "\033[0m"; }
static void print_dim(const char *s) { if (g_color) fprintf(stdout, "%s%s%s", c_dim(s), s, c_off()); else fputs(s, stdout); }
static bool g_config_json = false;
static uid_t g_ruid = 0, g_rgid = 0;
static void chown_to_ruid(const char *path) {
    if (g_ruid != 0 && path) (void)chown(path, g_ruid, g_rgid);
}
/* Become root directly: setuid(0) when launched setuid/euid0, else
   re-exec through sudo. --no-root / BEAST_NO_ROOT=1 drops privileges. */
static void root_elevation(int argc, char **argv, bool no_root) {
    g_ruid = getuid(); g_rgid = getgid();
    if (no_root || (getenv("BEAST_NO_ROOT") && strcmp(getenv("BEAST_NO_ROOT"), "0") != 0)) {
        if (geteuid() == 0 && g_ruid != 0) { (void)setgid(g_rgid); (void)setuid(g_ruid); }
        return;
    }
    if (geteuid() == 0) { (void)setgid(0); (void)setuid(0); return; }
    if (g_ruid == 0) { (void)setuid(0); return; }
    char **nv = xmalloc(((size_t)argc + 3) * sizeof(char *));
    nv[0] = "sudo"; nv[1] = "--"; nv[2] = argv[0];
    for (int i = 1; i < argc; i++) nv[i + 2] = argv[i];
    nv[argc + 2] = NULL;
    execv("/usr/bin/sudo", nv);
    execvp("sudo", nv);
    fprintf(stderr, "[beast] warning: not root and sudo unavailable; continuing as uid %d\n", (int)g_ruid);
}

static bool check_health(void) {
    /* health path: base prefix minus trailing /v1, + /health */
    char prefix[256]; snprintf(prefix, sizeof prefix, "%s", g_base.prefix);
    size_t pl = strlen(prefix);
    if (pl >= 3 && strcmp(prefix + pl - 3, "/v1") == 0) prefix[pl - 3] = 0;
    char path[512]; snprintf(path, sizeof path, "%s/health", prefix);
    g_http_quiet = true;
    char *body = http_request(&g_base, "GET", path, NULL);
    g_http_quiet = false;
    if (!body) return false;
    bool ok = strstr(body, "\"status\":\"ok\"") || strstr(body, "\"status\": \"ok\"") || strstr(body, "\"ok\"");
    free(body);
    return ok;
}

static void fetch_tools(void) {
    char path[512];
    snprintf(path, sizeof path, "%s", g_tools_url.prefix[0] ? g_tools_url.prefix : "/tools");
    if (g_tools_url.prefix[0] && strcmp(g_tools_url.prefix, "/tools") != 0) {
        /* tools-url given as full URL like http://h:8080/tools -> prefix is /tools already */
    }
    char *body = http_request(&g_tools_url, "GET", path, NULL);
    if (!body) {
        fprintf(stderr, "[beast] warning: could not fetch tools from %s%s\n", g_tools_url.host, path);
        return;
    }
    const char *cursor = body;
    while (true) {
        const char *tpos = strstr(cursor, "\"tool\":\"");
        if (!tpos) break;
        const char *name_start = tpos + strlen("\"tool\":\"");
        const char *name_end = strchr(name_start, '"');
        if (!name_end) break;
        char *name = xstrndup(name_start, (size_t)(name_end - name_start));
        /* entry bounds: up to next entry's "tool" or end */
        const char *next_entry = strstr(name_end, "\"tool\":\"");
        const char *defpos = strstr(name_end, "\"definition\":");
        /* write flag: search between name and definition */
        bool is_write = true;
        const char *wpos = strstr(name_end, "\"write\":");
        if (wpos && (!defpos || wpos < defpos)) {
            const char *wp = skip_ws(wpos + strlen("\"write\":"));
            is_write = (strncmp(wp, "true", 4) == 0);
        }
        char *type = NULL;
        {
            const char *tp = strstr(name_end, "\"type\":\"");
            if (tp && (!defpos || tp < defpos || strstr(name_end, "\"type\":\"function\"") != tp)) {
                const char *ts = tp + strlen("\"type\":\"");
                const char *te = strchr(ts, '"');
                if (te) type = xstrndup(ts, (size_t)(te - ts));
            }
        }
        char *definition = NULL;
        if (defpos) {
            const char *brace = strchr(defpos, '{');
            if (brace) definition = extract_object(brace);
        }
        if (definition) {
            g_tools = xrealloc(g_tools, (g_ntools + 1) * sizeof(ToolDef));
            g_tools[g_ntools].name = name;
            g_tools[g_ntools].write = is_write;
            g_tools[g_ntools].type = type ? type : xstrdup("builtin");
            g_tools[g_ntools].definition = definition;
            g_ntools++;
        } else {
            free(name); free(type);
        }
        cursor = next_entry ? next_entry : name_end;
        if (!next_entry) break;
    }
    free(body);
}

static const ToolDef *find_tool(const char *name) {
    for (size_t i = 0; i < g_ntools; i++)
        if (strcmp(g_tools[i].name, name) == 0) return &g_tools[i];
    return NULL;
}

/* ------------------------------------------------------------------ */
/* streaming accumulation                                             */

typedef struct { char *id; char *name; StrBuf arguments; } ToolCallAcc;
typedef struct {
    StrBuf content, reasoning;
    ToolCallAcc *calls; size_t ncalls, capcalls;
    bool thinking_open;
    Config *cfg;
    double prompt_tps, gen_tps;      /* measured this round (0 = unknown) */
    long prompt_tokens, completion_tokens;
} StreamCtx;
static double g_tps_prompt = 320.0;  /* EMA of measured rates (tok/s) */
static double g_tps_gen = 33.0;

static ToolCallAcc *acc_for(StreamCtx *ctx, long idx) {
    if (idx < 0) idx = 0;
    if ((size_t)idx >= ctx->capcalls) {
        size_t old = ctx->capcalls;
        ctx->capcalls = (size_t)idx + 4;
        ctx->calls = xrealloc(ctx->calls, ctx->capcalls * sizeof(ToolCallAcc));
        for (size_t i = old; i < ctx->capcalls; i++) {
            ctx->calls[i].id = NULL; ctx->calls[i].name = NULL; sb_init(&ctx->calls[i].arguments);
        }
    }
    if ((size_t)idx + 1 > ctx->ncalls) ctx->ncalls = (size_t)idx + 1;
    return &ctx->calls[idx];
}

/* parse one tool_calls array object text into accumulator slot */
static void parse_toolcall_object(StreamCtx *ctx, const char *obj) {
    long idx = 0;
    find_int_value(obj, "index", &idx);
    ToolCallAcc *acc = acc_for(ctx, idx);
    char *id = find_str_value(obj, "id");
    if (id) { free(acc->id); acc->id = id; }
    const char *fpos = strstr(obj, "\"function\":");
    if (!fpos) return;
    const char *brace = strchr(fpos, '{');
    if (!brace) return;
    char *fn = extract_object(brace);
    if (!fn) return;
    char *nm = find_str_value(fn, "name");
    if (nm) { free(acc->name); acc->name = nm; }
    char *args = find_str_value(fn, "arguments");
    if (args) { sb_puts(&acc->arguments, args); free(args); }
    free(fn);
}

static void stream_line_cb(const char *data, void *vctx) {
    StreamCtx *ctx = vctx;
    if (strcmp(data, "[DONE]") == 0) return;
    /* measured rates + usage when the server includes them */
    {
        double v;
        if (parse_double_after(data, "\"prompt_per_second\"", &v)) ctx->prompt_tps = v;
        if (parse_double_after(data, "\"predicted_per_second\"", &v)) ctx->gen_tps = v;
        long lv;
        if (find_int_value(data, "\"prompt_tokens\"", &lv)) ctx->prompt_tokens = lv;
        if (find_int_value(data, "\"completion_tokens\"", &lv)) ctx->completion_tokens = lv;
    }
    /* reasoning_content */
    const char *rp = strstr(data, "\"reasoning_content\":");
    if (rp) {
        rp = skip_ws(rp + strlen("\"reasoning_content\":"));
        if (*rp == '"') {
            char *txt = json_parse_string(rp, NULL);
            if (*txt) {
                sb_puts(&ctx->reasoning, txt);
                if (ctx->cfg->show_thinking && !ctx->cfg->json_mode) {
                    if (!ctx->thinking_open) { print_dim("\n<thinking>\n"); ctx->thinking_open = true; }
                    print_dim(txt); fflush(stdout);
                }
            }
            free(txt);
        }
    }
    /* content (only the delta content key; reasoning_content won't match) */
    const char *cp = strstr(data, "\"content\":");
    /* avoid matching content inside tool_calls arguments: delta content key
       appears before tool_calls in llama.cpp chunks; also require not inside
       an arguments string by checking position relative to tool_calls key. */
    const char *tcp = strstr(data, "\"tool_calls\":");
    if (cp && (!tcp || cp < tcp)) {
        cp = skip_ws(cp + strlen("\"content\":"));
        if (*cp == '"') {
            char *txt = json_parse_string(cp, NULL);
            if (*txt) {
                sb_puts(&ctx->content, txt);
                if (!ctx->cfg->json_mode) {
                    if (ctx->thinking_open) { print_dim("\n</thinking>\n"); ctx->thinking_open = false; }
                    fputs(txt, stdout); fflush(stdout);
                }
            }
            free(txt);
        }
    }
    /* tool_calls deltas */
    if (tcp) {
        const char *arr = strchr(tcp, '[');
        const char *p = arr ? arr + 1 : NULL;
        while (p) {
            const char *brace = strchr(p, '{');
            if (!brace) break;
            /* stop at array end before next object handled by object balance */
            char *obj = extract_object(brace);
            if (!obj) break;
            parse_toolcall_object(ctx, obj);
            p = brace + (ptrdiff_t)strlen(obj);
            free(obj);
            p = skip_ws(p);
            if (*p == ',') { p++; continue; }
            break;
        }
    }
}

/* ------------------------------------------------------------------ */
/* agent                                                              */

/* ---- adaptive profile / memory / project context ------------------- */
static char g_lang_hint[24] = "";

static char *beast_home_dir(void) {
    const char *home = getenv("HOME") ? getenv("HOME") : "/root";
    char *p = NULL;
    if (asprintf(&p, "%s/.local/share/beast", home) < 0) return xstrdup("/tmp/beast");
    return p;
}
static char *read_text_file(const char *path) {
    FILE *fh = fopen(path, "rb");
    if (!fh) return NULL;
    StrBuf b; sb_init(&b);
    char buf[4096]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, fh)) > 0) sb_putsn(&b, buf, n);
    fclose(fh);
    return b.s;
}
static void ensure_beast_files(char **profile_path_out, char **memory_path_out) {
    char *dir = beast_home_dir();
    char cmd[1024];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", dir);
    if (system(cmd) != 0) { /* best effort */ }
    chown_to_ruid(dir);
    char *profile = NULL, *memory = NULL;
    if (asprintf(&profile, "%s/profile.md", dir) < 0) profile = xstrdup("profile.md");
    if (asprintf(&memory, "%s/memory.md", dir) < 0) memory = xstrdup("memory.md");
    free(dir);
    if (access(profile, F_OK) != 0) {
        FILE *fh = fopen(profile, "w");
        if (fh) {
            fputs("# Beast user profile (auto-seeded 2026-12-09, edit freely)\n"
                  "- User: eeee, Hugging Face BlacktechY. German speaker: answer in German\n"
                  "  unless the user writes English. Direct, fast, playful style.\n"
                  "- Once direction is clear, act; do not ask unnecessary questions.\n"
                  "- Prefers C / Lisp / ASM over Python for own tooling.\n"
                  "- Hardware: GTX 1070 8GB (sm_61), 6 cores, 15GB RAM, single disk.\n"
                  "- Projects: modded llama.cpp forks in ~/llama.cpp-mod,\n"
                  "  ~/llama.cpp-godcoder-mod, ~/llama-cpp-turboquant; own engine\n"
                  "  ~/Schreibtisch/llamatot (sm_61 inference, MCP agent CLI);\n"
                  "  Marvin MCP on HF Spaces (BlacktechY/marvin-act-mcp);\n"
                  "  local GGUF models in ~/models, ~/Downloads,\n"
                  "  /opt/silicon-hippocampus/models, /models.\n"
                  "- Blanket preservation backup 2026-12-09: ~/backups/preserve-2026-12-09\n"
                  "  and private HF dataset BlacktechY/preserve-2026-12-09.\n", fh);
            fclose(fh);
        }
    }
    if (access(memory, F_OK) != 0) {
        FILE *fh = fopen(memory, "w");
        if (fh) { fputs("# Beast long-term memory (add via /remember <fact>)\n", fh); fclose(fh); }
    }
    *profile_path_out = profile;
    *memory_path_out = memory;
}
static char *shell_single_quote(const char *s) {
    StrBuf b; sb_init(&b); sb_putc(&b, '\'');
    for (; *s; s++) {
        if (*s == '\'') sb_puts(&b, "'\\''");
        else sb_putc(&b, *s);
    }
    sb_putc(&b, '\'');
    return b.s;
}
static char *popen_read(const char *cmd) {
    FILE *pp = popen(cmd, "r");
    if (!pp) return xstrdup("");
    StrBuf b; sb_init(&b);
    char buf[1024]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, pp)) > 0) sb_putsn(&b, buf, n);
    pclose(pp);
    /* trim trailing whitespace/newlines */
    size_t l = strlen(b.s);
    while (l && isspace((unsigned char)b.s[l - 1])) b.s[--l] = 0;
    return b.s;
}
static void append_project_context(StrBuf *b, const char *cwd) {
    char *qcwd = shell_single_quote(cwd);
    char *cmd = NULL;
    StrBuf gitinfo; sb_init(&gitinfo);
    if (asprintf(&cmd, "git -c safe.directory='*' -C %s rev-parse --abbrev-ref HEAD 2>/dev/null", qcwd) >= 0) {
        char *branch = popen_read(cmd); free(cmd);
        if (*branch) {
            char *cmd2 = NULL;
            sb_printf(&gitinfo, "git branch %s", branch);
            if (asprintf(&cmd2, "git -c safe.directory='*' -C %s status --short 2>/dev/null | wc -l", qcwd) >= 0) {
                char *dirty = popen_read(cmd2); free(cmd2);
                sb_printf(&gitinfo, ", %s uncommitted entries", dirty); free(dirty);
            }
            if (asprintf(&cmd2, "git -c safe.directory='*' -C %s log -1 --format='%%h %%s' 2>/dev/null", qcwd) >= 0) {
                char *last = popen_read(cmd2); free(cmd2);
                if (*last) sb_printf(&gitinfo, ", last commit: %s", last);
                free(last);
            }
        }
        free(branch);
    }
    DIR *d = opendir(cwd);
    StrBuf listing; sb_init(&listing);
    if (d) {
        struct dirent *e; int count = 0;
        while ((e = readdir(d)) != NULL && count < 25) {
            if (e->d_name[0] == '.') continue;
            if (count) sb_puts(&listing, ", ");
            sb_puts(&listing, e->d_name); count++;
        }
        closedir(d);
        if (count == 25) sb_puts(&listing, ", ...");
    }
    sb_puts(b, "\nProject context: cwd ");
    sb_puts(b, cwd); sb_puts(b, ". ");
    if (gitinfo.len) { sb_puts(b, "Git: "); sb_puts(b, gitinfo.s); sb_puts(b, ". "); }
    else sb_puts(b, "Not a git repository. ");
    sb_printf(b, "Top-level entries: %s", listing.len ? listing.s : "(empty/unreadable)");
    free(qcwd); sb_free(&gitinfo); sb_free(&listing);
}

static const char *detect_language(const char *text) {
    static const char *de[] = {" und ", " ist ", " der ", " die ", " das ", " nicht ",
                               " ein ", " eine ", " mit ", " fuer ", " für ", "ich ", "du ",
                               " bitte ", " jetzt ", " kann ", "mach", "finde", "baue", NULL};
    static const char *en[] = {" the ", " and ", " is ", " please ", " with ", " you ",
                               " this ", " that ", " what ", " how ", "write", "make ", NULL};
    /* pad with spaces for boundary matching */
    StrBuf b; sb_init(&b); sb_putc(&b, ' '); sb_puts(&b, text); sb_putc(&b, ' ');
    int ds = 0, es = 0;
    for (int i = 0; de[i]; i++) if (strcasestr(b.s, de[i])) ds++;
    for (int i = 0; en[i]; i++) if (strcasestr(b.s, en[i])) es++;
    sb_free(&b);
    if (ds > es && ds >= 2) return "Deutsch (German)";
    if (es > ds && es >= 2) return "English";
    return "";
}

/* ---- observation: learn from the user's own usage (local only) ------ */
static bool g_observe = true;
typedef struct { char *key; long count; } Counter;
static Counter *g_counters = NULL;
static size_t g_ncounters = 0, g_capcounters = 0;

static char *obs_path(const char *name) {
    char *dir = beast_home_dir(); char *p = NULL;
    if (asprintf(&p, "%s/%s", dir, name) < 0) p = xstrdup(name);
    free(dir); return p;
}
static long stat_get(const char *key) {
    for (size_t i = 0; i < g_ncounters; i++)
        if (strcmp(g_counters[i].key, key) == 0) return g_counters[i].count;
    return 0;
}
static void stats_inc(const char *key) {
    for (size_t i = 0; i < g_ncounters; i++) {
        if (strcmp(g_counters[i].key, key) == 0) { g_counters[i].count++; return; }
    }
    if (g_ncounters == g_capcounters) {
        g_capcounters = g_capcounters ? g_capcounters * 2 : 64;
        g_counters = xrealloc(g_counters, g_capcounters * sizeof(Counter));
    }
    g_counters[g_ncounters].key = xstrdup(key);
    g_counters[g_ncounters].count = 1;
    g_ncounters++;
}
static void stats_save(void) {
    char *path = obs_path("stats.tsv");
    FILE *fh = fopen(path, "w");
    if (!fh) { free(path); return; }
    for (size_t i = 0; i < g_ncounters; i++)
        fprintf(fh, "%s\t%ld\n", g_counters[i].key, g_counters[i].count);
    fclose(fh); chown_to_ruid(path); free(path);
}
static void stats_load(void) {
    char *path = obs_path("stats.tsv");
    char *txt = read_text_file(path);
    free(path);
    if (!txt) return;
    char *save = NULL;
    for (char *ln = strtok_r(txt, "\n", &save); ln; ln = strtok_r(NULL, "\n", &save)) {
        char *tab = strchr(ln, '\t');
        if (!tab) continue;
        *tab = 0;
        long v = strtol(tab + 1, NULL, 10);
        stats_inc(ln);
        if (v > 1) g_counters[g_ncounters - 1].count = v;
    }
    free(txt);
}
static void obs_log(const char *kind, const char *detail) {
    if (!g_observe) return;
    char *path = obs_path("observations.log");
    FILE *fh = fopen(path, "a");
    free(path);
    if (!fh) return;
    time_t t = time(NULL); struct tm tmv;
    localtime_r(&t, &tmv);
    char ts[32]; strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", &tmv);
    StrBuf d; sb_init(&d);
    for (const char *p = detail; *p && d.len < 200; p++)
        sb_putc(&d, (*p == '\n' || *p == '\r') ? ' ' : *p);
    fprintf(fh, "%s\t%s\t%s\n", ts, kind, d.s);
    fclose(fh); sb_free(&d);
    { char *pp = obs_path("observations.log"); chown_to_ruid(pp); free(pp); }
}
static void stats_cat_top(const char *prefix, StrBuf *out, int topn) {
    /* simple selection: repeatedly pick max remaining */
    bool *used = calloc(g_ncounters ? g_ncounters : 1, sizeof(bool));
    int added = 0;
    for (int round = 0; round < topn; round++) {
        long best = -1; size_t bi = 0;
        for (size_t i = 0; i < g_ncounters; i++) {
            if (used[i]) continue;
            if (strncmp(g_counters[i].key, prefix, strlen(prefix)) != 0) continue;
            if (g_counters[i].count > best) { best = g_counters[i].count; bi = i; }
        }
        if (best < 0) break;
        used[bi] = true;
        if (added) sb_puts(out, ", ");
        sb_printf(out, "%s(%ld)", g_counters[bi].key + strlen(prefix), best);
        added++;
    }
    free(used);
    if (!added) sb_puts(out, "none yet");
}
static char *derived_profile(void) {
    if (!g_ncounters) return xstrdup("");
    StrBuf b; sb_init(&b);
    sb_printf(&b, "Total turns observed: %ld. ", stat_get("turn"));
    long de = stat_get("lang:Deutsch (German)"), en = stat_get("lang:English");
    if (de || en) sb_printf(&b, "Language used: %s (%ld German / %ld English turns). ",
                            de >= en ? "German" : "English", de, en);
    sb_puts(&b, "Most-used tools: "); stats_cat_top("tool:", &b, 6); sb_puts(&b, ". ");
    sb_puts(&b, "Frequent working directories: "); stats_cat_top("cwd:", &b, 4); sb_puts(&b, ". ");
    sb_puts(&b, "Write approvals approved/denied per tool: ");
    /* compact approve listing */
    {
        bool any = false;
        for (size_t i = 0; i < g_ncounters; i++) {
            if (strncmp(g_counters[i].key, "approve:", 8) != 0) continue;
            const char *tool = g_counters[i].key + 8;
            char *dk = NULL; if (asprintf(&dk, "deny:%s", tool) < 0) continue;
            long dn = stat_get(dk); free(dk);
            if (any) sb_puts(&b, ", ");
            sb_printf(&b, "%s %ld/%ld", tool, g_counters[i].count, dn);
            any = true;
        }
        if (!any) sb_puts(&b, "none yet");
    }
    sb_putc(&b, '.');
    return b.s;
}
static void init_observation(void) {
    char *dir = beast_home_dir();
    char cmd[1024]; snprintf(cmd, sizeof cmd, "mkdir -p '%s'", dir);
    if (system(cmd) != 0) { /* best effort */ }
    free(dir);
    stats_load();
    obs_log("session_start", "beast cli started");
}

static char *make_system(const char *cwd) {
    char *profile_path = NULL, *memory_path = NULL;
    ensure_beast_files(&profile_path, &memory_path);
    char *profile = read_text_file(profile_path);
    char *memory = read_text_file(memory_path);
    free(profile_path); free(memory_path);
    StrBuf b; sb_init(&b);
    sb_printf(&b,
        "You are Beast, a local coding agent powered by a modded llama.cpp server "
        "(Gemma-4). Use the provided tools whenever you need file, search or command "
        "information instead of guessing. Prefer absolute paths. "
        "After tool results, answer the user directly and concisely.", cwd);
    if (g_lang_hint[0])
        sb_printf(&b, " The user's current language is %s: answer in that language.", g_lang_hint);
    else
        sb_puts(&b, " Answer in the user's language.");
    append_project_context(&b, cwd);
    if (profile && *profile) sb_printf(&b, "\n\nUser profile:\n%s", profile);
    if (memory && *memory) sb_printf(&b, "\n\nLong-term memory about the user:\n%s", memory);
    {
        char *obs = derived_profile();
        if (obs && *obs) sb_printf(&b, "\n\nObserved usage patterns (auto-learned from this user's own CLI history):\n%s", obs);
        free(obs);
    }
    free(profile); free(memory);
    return b.s;
}

typedef struct { char **items; size_t n, cap; } StrList;
static void sl_push(StrList *l, char *s) {
    if (l->n == l->cap) { l->cap = l->cap ? l->cap * 2 : 16; l->items = xrealloc(l->items, l->cap * sizeof(char*)); }
    l->items[l->n++] = s;
}
/* absolutize path-like string params for known tools + inject cwd if schema has it */
static const char *const ABS_TOOLS[] = {
    "read_file", "write_file", "edit_file", "delete_file",
    "list_directory", "copy_file", "move_file", "make_directory", NULL
};
static bool in_list(const char *const *list, const char *s) {
    for (; *list; list++) if (strcmp(*list, s) == 0) return true;
    return false;
}
static char *absolutize_args(const char *tool, const char *args_json, const char *cwd, const ToolDef *def) {
    char *result = xstrdup(args_json);
    if (in_list(ABS_TOOLS, tool)) {
        const char *keys[] = {"path", "source", "destination", NULL};
        for (int ki = 0; keys[ki]; ki++) {
            /* find span of each occurrence's value */
            const char *search = result;
            while (true) {
                char pat[64]; snprintf(pat, sizeof pat, "\"%s\"", keys[ki]);
                const char *kp = strstr(search, pat);
                if (!kp) break;
                const char *p = skip_ws(kp + strlen(pat));
                if (*p != ':') { search = kp + strlen(pat); continue; }
                p = skip_ws(p + 1);
                if (*p != '"') { search = p; continue; }
                const char *vend = NULL;
                char *val = json_parse_string(p, &vend);
                char *newval = NULL;
                if (val[0] && val[0] != '/' && val[0] != '~') {
                    StrBuf nb; sb_init(&nb);
                    sb_printf(&nb, "%s/%s", cwd, val);
                    newval = nb.s;
                }
                free(val);
                if (!newval) break; /* first occurrence only per key */
                char *q = json_quote(newval);
                StrBuf nb; sb_init(&nb);
                sb_putsn(&nb, result, (size_t)(p - result));
                sb_puts(&nb, q);
                sb_puts(&nb, vend);
                free(result); free(q); free(newval);
                result = nb.s;
                break;
            }
        }
    }
    if (def && def->definition && strstr(def->definition, "\"cwd\"") &&
        !strstr(result, "\"cwd\"")) {
        /* inject "cwd":"..." before closing brace */
        char *trim = result;
        /* args_json should be an object; rebuild minimal */
        char *qcwd = json_quote(cwd);
        StrBuf nb; sb_init(&nb);
        char *end = result + strlen(result);
        while (end > trim && isspace((unsigned char)end[-1])) end--;
        if (end > trim && end[-1] == '}') {
            /* check empty object */
            const char *p = trim + 1; while (*p && isspace((unsigned char)*p)) p++;
            sb_putsn(&nb, trim, (size_t)(end - 1 - trim));
            if (!(p == end - 1)) sb_putc(&nb, ',');
            sb_printf(&nb, "\"cwd\":%s", qcwd);
            sb_putc(&nb, '}');
            free(result); result = nb.s;
        }
        free(qcwd);
    }
    return result;
}

static Config *g_cfg = NULL;
static StrList g_events; /* json strings, for --json mode */

static void event_log(const char *name, const char *args, bool approved, bool is_write) {
    StrBuf b; sb_init(&b);
    sb_puts(&b, "{\"name\":"); sb_json_string(&b, name);
    sb_printf(&b, ",\"approved\":%s,\"write\":%s,\"params\":%s}",
              approved ? "true" : "false", is_write ? "true" : "false", args);
    sl_push(&g_events, b.s);
}

/* ---- HF Space MCP client (via curl subprocess for TLS) ------------- */
typedef struct { char *name; char *definition; } HfToolDef;
static HfToolDef *g_hf_tools = NULL;
static size_t g_nhf_tools = 0;

static const HfToolDef *find_hf_tool(const char *name) {
    for (size_t i = 0; i < g_nhf_tools; i++)
        if (!strcmp(g_hf_tools[i].name, name)) return &g_hf_tools[i];
    return NULL;
}
static bool hf_is_write_tool(const char *name) {
    return !strcmp(name, "artifact_register") || !strcmp(name, "run_evidence") ||
           !strcmp(name, "code_review_paths");
}
/* balanced [...] array substring starting at '[' */
static char *extract_array(const char *p) {
    if (!p || *p != '[') return NULL;
    int depth = 0; bool in_str = false, esc = false;
    for (const char *q = p; *q; q++) {
        char c = *q;
        if (esc) { esc = false; continue; }
        if (c == '\\' && in_str) { esc = true; continue; }
        if (c == '"') { in_str = !in_str; continue; }
        if (in_str) continue;
        if (c == '[' || c == '{') depth++;
        else if (c == ']' || c == '}') { depth--; if (depth == 0) return xstrndup(p, (size_t)(q - p) + 1); }
    }
    return NULL;
}
/* POST JSON to an https/http URL via curl; returns body or NULL */
static char *curl_post_json(const char *url, const char *payload) {
    if (strchr(url, '\'')) return NULL;
    char tmpl[] = "/tmp/beast-hf-XXXXXX";
    int tfd = mkstemp(tmpl);
    if (tfd < 0) return NULL;
    FILE *tf = fdopen(tfd, "w");
    if (!tf) return NULL;
    fputs(payload, tf); fclose(tf);
    char cmd[2048];
    snprintf(cmd, sizeof cmd, "curl -s -m 180 -X POST '%s' -H 'Content-Type: application/json' --data-binary @%s 2>/dev/null",
             url, tmpl);
    char *out = popen_read(cmd);
    unlink(tmpl);
    if (!out || !*out) { free(out); return NULL; }
    return out;
}
static void hf_fetch_tools(void) {
    if (!g_cfg || !g_cfg->via_hf) return;
    const char *init = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{},\"clientInfo\":{\"name\":\"beast-cli\",\"version\":\"1.1\"}}}";
    char *r1 = curl_post_json(g_cfg->hf_url, init);
    free(r1);
    const char *list = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}";
    char *resp = curl_post_json(g_cfg->hf_url, list);
    if (!resp) {
        fprintf(stderr, "[beast] warning: HF MCP unreachable at %s\n", g_cfg->hf_url);
        return;
    }
    const char *tp = strstr(resp, "\"tools\":");
    const char *arr = tp ? strchr(tp, '[') : NULL;
    char *arrtxt = arr ? extract_array(arr) : NULL;
    free(resp);
    if (!arrtxt) { fprintf(stderr, "[beast] warning: HF tools/list unparseable\n"); return; }
    const char *p = arrtxt;
    while ((p = strchr(p, '{')) != NULL) {
        char *obj = extract_object(p);
        if (!obj) break;
        char *name = find_str_value(obj, "name");
        char *desc = find_str_value(obj, "description");
        const char *ip = strstr(obj, "\"inputSchema\":");
        char *schema = NULL;
        if (ip) { const char *b = strchr(ip, '{'); if (b) schema = extract_object(b); }
        if (name && schema) {
            StrBuf def; sb_init(&def);
            sb_puts(&def, "{\"type\":\"function\",\"function\":{\"name\":");
            sb_json_string(&def, name);
            sb_puts(&def, ",\"description\":"); sb_json_string(&def, desc ? desc : "");
            sb_printf(&def, ",\"parameters\":%s}}", schema);
            g_hf_tools = xrealloc(g_hf_tools, (g_nhf_tools + 1) * sizeof(HfToolDef));
            g_hf_tools[g_nhf_tools].name = name;
            g_hf_tools[g_nhf_tools].definition = def.s;
            g_nhf_tools++;
        } else { free(name); }
        free(desc); free(schema);
        p = p + strlen(obj);
        free(obj);
    }
    free(arrtxt);
    fprintf(stderr, "[beast] HF MCP: %zu tools loaded from %s\n", g_nhf_tools, g_cfg->hf_url);
}
static char *hf_mcp_call(const char *name, const char *args_json) {
    StrBuf payload; sb_init(&payload);
    sb_puts(&payload, "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{\"name\":");
    sb_json_string(&payload, name);
    sb_printf(&payload, ",\"arguments\":%s}}", (args_json && *args_json) ? args_json : "{}");
    char *resp = curl_post_json(g_cfg->hf_url, payload.s);
    sb_free(&payload);
    if (!resp) return xstrdup("{\"error\": \"HF MCP call failed (curl)\"}");
    char *txt = NULL;
    {
        const char *tp = strstr(resp, "\"text\":");
        if (tp) {
            const char *vp = skip_ws(tp + strlen("\"text\":"));
            if (*vp == '"') txt = json_parse_string(vp, NULL);
        }
    }
    bool is_err = strstr(resp, "\"isError\":true") != NULL;
    StrBuf out; sb_init(&out);
    if (is_err) sb_puts(&out, "{\"error\": \"HF tool error\", \"detail\": ");
    if (txt) sb_json_string(&out, txt);
    else sb_json_string(&out, resp);
    if (is_err) sb_puts(&out, "}");
    free(txt); free(resp);
    return out.s;
}

/* execute a server tool; returns malloc'd result text (truncated) */
static char *execute_tool(const char *name, const char *args_json, const char *cwd) {
    const ToolDef *def = find_tool(name);
    const HfToolDef *hfdef = find_hf_tool(name);
    bool is_write = hfdef ? hf_is_write_tool(name) : (def ? def->write : true);
    char *args = hfdef ? xstrdup(args_json) : absolutize_args(name, args_json, cwd, def);

    bool approved = true;
    if (is_write && g_cfg->readonly) {
        approved = false;
        fprintf(stderr, "[beast] denied write tool %s (readonly mode)\n", name);
    } else if (is_write && !g_cfg->yolo) {
        if (g_cfg->json_mode || !isatty(STDIN_FILENO)) {
            approved = false;
            fprintf(stderr, "[beast] denied write tool %s (non-interactive; use --yolo to allow)\n", name);
        } else {
            /* adaptive trust: learned from this user's own history */
            char *ak = NULL, *dk = NULL;
            if (asprintf(&ak, "approve:%s", name) >= 0 && asprintf(&dk, "deny:%s", name) >= 0) {
                long ap = stat_get(ak), dn = stat_get(dk);
                if (ap >= 3 && dn == 0) {
                    approved = true;
                    fprintf(stderr, "[beast] auto-approved %s (you approved it %ldx before, never denied)\n", name, ap);
                }
            }
            free(ak); free(dk);
            if (!approved) {
                fprintf(stderr, "\033[33m[beast] execute %s(%.300s)? [y/N] \033[0m", name, args);
                fflush(stderr);
                char buf[64];
                approved = false;
                if (fgets(buf, sizeof buf, stdin)) {
                    char *s = buf; while (*s && isspace((unsigned char)*s)) s++;
                    if (!strncasecmp(s, "y", 1) || !strncasecmp(s, "j", 1)) approved = true;
                }
                char *k1 = NULL, *k2 = NULL;
                if (asprintf(&k1, approved ? "approve:%s" : "deny:%s", name) >= 0) {
                    stats_inc(k1); free(k1);
                }
                (void)k2;
                stats_save();
            }
        }
    }
    event_log(name, args, approved, is_write);
    {
        char *tk = NULL;
        if (approved && asprintf(&tk, "tool:%s", name) >= 0) { stats_inc(tk); free(tk); }
        char *detail = NULL;
        if (asprintf(&detail, "%s %s args=%s", name, approved ? "approved" : "DENIED", args) >= 0) {
            obs_log("tool", detail); free(detail);
        }
        if (approved) stats_save();
    }
    if (!approved) {
        free(args);
        return xstrdup("{\"error\": \"user rejected tool execution\"}");
    }
    if (hfdef) {
        char *r = hf_mcp_call(name, args);
        free(args);
        if (strlen(r) > RESULT_MAX) {
            char *tr = xstrndup(r, RESULT_MAX);
            StrBuf nb; sb_init(&nb);
            sb_printf(&nb, "%s\n[...truncated %zu chars...]", tr, strlen(r) - RESULT_MAX);
            free(tr); free(r);
            return nb.s;
        }
        return r;
    }
    /* capture path for post-write verification read-back */
    char *verify_path = NULL;
    if (!strcmp(name, "write_file") || !strcmp(name, "edit_file") || !strcmp(name, "apply_diff"))
        verify_path = find_str_value(args, "path");
    StrBuf body; sb_init(&body);
    sb_puts(&body, "{\"tool\":"); sb_json_string(&body, name);
    sb_printf(&body, ",\"params\":%s}", args);
    free(args);
    char path[512];
    snprintf(path, sizeof path, "%s", g_tools_url.prefix[0] ? g_tools_url.prefix : "/tools");
    char *resp = http_request(&g_tools_url, "POST", path, body.s);
    sb_free(&body);
    if (!resp) { free(verify_path); return xstrdup("{\"error\": \"tool execution failed (http)\"}"); }
    /* self-verification: read back files we just wrote and show the model proof */
    if (verify_path && !strstr(resp, "\"error\"")) {
        StrBuf vb; sb_init(&vb);
        sb_puts(&vb, "{\"tool\":\"read_file\",\"params\":{\"path\":");
        sb_json_string(&vb, verify_path);
        sb_puts(&vb, "}}");
        char *vr = http_request(&g_tools_url, "POST", path, vb.s);
        sb_free(&vb);
        if (vr) {
            char *vc = find_str_value(vr, "plain_text_response");
            if (!vc) vc = find_str_value(vr, "content");
            if (!vc) vc = xstrndup(vr, 500);
            StrBuf nb; sb_init(&nb);
            sb_printf(&nb, "%s\n[beast verification: read_file %s returned: %.1000s]", resp, verify_path, vc);
            free(vc); free(vr); free(resp); resp = nb.s;
            char *vk = NULL;
            if (asprintf(&vk, "{\"path\":%s}", json_quote(verify_path)) >= 0) {
                event_log("verify_read_file", vk, true, false); free(vk);
            }
            obs_log("verify", verify_path);
        }
    }
    free(verify_path);
    if (strlen(resp) > RESULT_MAX) {
        char *trunc = xstrndup(resp, RESULT_MAX);
        StrBuf nb; sb_init(&nb);
        sb_printf(&nb, "%s\n[...truncated %zu chars...]", trunc, strlen(resp) - RESULT_MAX);
        free(trunc); free(resp);
        return nb.s;
    }
    return resp;
}

static char *build_tools_array(bool readonly) {
    StrBuf b; sb_init(&b); sb_putc(&b, '[');
    bool first = true;
    for (size_t i = 0; i < g_ntools; i++) {
        if (readonly && g_tools[i].write) continue;
        if (!first) sb_putc(&b, ',');
        sb_puts(&b, g_tools[i].definition);
        first = false;
    }
    for (size_t i = 0; i < g_nhf_tools; i++) {
        if (readonly && hf_is_write_tool(g_hf_tools[i].name)) continue;
        if (!first) sb_putc(&b, ',');
        sb_puts(&b, g_hf_tools[i].definition);
        first = false;
    }
    sb_putc(&b, ']');
    return b.s;
}

/* fallback: model emitted a JSON tool call as text */
static bool fallback_tool_call(const char *content, char **name_out, char **args_out) {
    const char *p = content;
    while ((p = strstr(p, "\"tool\"")) != NULL) {
        const char *q = skip_ws(p + strlen("\"tool\""));
        if (*q != ':') { p += 6; continue; }
        q = skip_ws(q + 1);
        if (*q != '"') { p += 6; continue; }
        char *name = json_parse_string(q, NULL);
        const char *params_key = strstr(q, "\"params\":");
        if (!params_key) params_key = strstr(q, "\"arguments\":");
        if (!params_key) { free(name); p = q; continue; }
        const char *v = skip_ws(params_key + (strstr(params_key, "\"params\":") == params_key
                                             ? strlen("\"params\":") : strlen("\"arguments\":")));
        char *args = NULL;
        if (*v == '{') args = extract_object(v);
        else if (*v == '"') args = json_parse_string(v, NULL);
        if (args) { *name_out = name; *args_out = args; return true; }
        free(name);
        p = q;
    }
    return false;
}

static char *get_system_prompt(const char *cwd) {
    if (g_cfg && g_cfg->system && *g_cfg->system) return xstrdup(g_cfg->system);
    return make_system(cwd);
}

/* one agent turn; appends to history (StrList of message JSON strings).
   returns malloc'd final content (possibly empty). */
static char *run_turn(StrList *history, const char *user_text, const char *cwd) {
    /* observation hooks: learn language/cwd/rhythm from this turn */
    {
        const char *lang = detect_language(user_text);
        if (*lang) snprintf(g_lang_hint, sizeof g_lang_hint, "%s", lang);
        stats_inc("turn");
        if (*lang) { char *k = NULL; if (asprintf(&k, "lang:%s", lang) >= 0) { stats_inc(k); free(k); } }
        { char *k = NULL; if (asprintf(&k, "cwd:%s", cwd) >= 0) { stats_inc(k); free(k); } }
        { time_t t = time(NULL); struct tm tmv; localtime_r(&t, &tmv);
          char *k = NULL; if (asprintf(&k, "hour:%d", tmv.tm_hour) >= 0) { stats_inc(k); free(k); } }
        obs_log("turn", user_text);
        stats_save();
    }
    {
        StrBuf m; sb_init(&m);
        sb_puts(&m, "{\"role\":\"user\",\"content\":");
        sb_json_string(&m, user_text); sb_putc(&m, '}');
        sl_push(history, m.s);
    }
    char *final_content = xstrdup("");
    /* local message list = system + copy of history pointers (shared) */
    StrList msgs = {0};
    char *sys = get_system_prompt(cwd);
    {
        StrBuf m; sb_init(&m);
        sb_puts(&m, "{\"role\":\"system\",\"content\":");
        sb_json_string(&m, sys); sb_putc(&m, '}');
        sl_push(&msgs, m.s);
    }
    free(sys);
    for (size_t i = 0; i < history->n; i++) sl_push(&msgs, history->items[i]);

    for (int step = 1; step <= g_cfg->max_steps; step++) {
        /* build payload */
        StrBuf payload; sb_init(&payload);
        sb_puts(&payload, "{\"model\":"); sb_json_string(&payload, g_cfg->model);
        sb_puts(&payload, ",\"messages\":[");
        {
            /* context compaction: when the transcript grows huge, shrink old
               tool results in the *request copy* (history keeps originals) */
            size_t total_chars = 0;
            for (size_t i = 0; i < msgs.n; i++) total_chars += strlen(msgs.items[i]);
            bool compact = total_chars > 180000;
            for (size_t i = 0; i < msgs.n; i++) {
                if (i) sb_putc(&payload, ',');
                const char *item = msgs.items[i];
                if (compact && i + 4 < msgs.n && strstr(item, "\"role\":\"tool\"")) {
                    char *cv = find_str_value(item, "content");
                    char *cid = find_str_value(item, "tool_call_id");
                    if (cv && strlen(cv) > 800) {
                        StrBuf tm; sb_init(&tm);
                        sb_puts(&tm, "{\"role\":\"tool\",\"tool_call_id\":");
                        sb_json_string(&tm, cid ? cid : "");
                        sb_puts(&tm, ",\"content\":");
                        char *tr = xstrndup(cv, 800);
                        StrBuf cb2; sb_init(&cb2); sb_printf(&cb2, "%s[...compacted by beast client for context...]", tr);
                        free(tr);
                        sb_json_string(&tm, cb2.s); sb_free(&cb2);
                        sb_putc(&tm, '}');
                        sb_puts(&payload, tm.s); sb_free(&tm);
                        free(cv); free(cid);
                        continue;
                    }
                    free(cv); free(cid);
                }
                sb_puts(&payload, item);
            }
        }
        sb_printf(&payload, "],\"temperature\":%g,\"max_tokens\":%d,\"stream\":%s",
                  g_cfg->temperature, g_cfg->max_tokens, g_cfg->no_stream ? "false" : "true");
        if (!g_cfg->no_tools && g_ntools) {
            char *tarr = build_tools_array(g_cfg->readonly);
            if (strcmp(tarr, "[]") != 0) {
                sb_printf(&payload, ",\"tools\":%s,\"tool_choice\":\"auto\"", tarr);
            }
            free(tarr);
        }
        if (!g_cfg->no_stream) sb_puts(&payload, ",\"stream_options\":{\"include_usage\":true}");
        sb_putc(&payload, '}');

        StreamCtx ctx = {0};
        sb_init(&ctx.content); sb_init(&ctx.reasoning); ctx.cfg = g_cfg;
        char path[512];
        snprintf(path, sizeof path, "%s/chat/completions", g_base.prefix);

        bool ok;
        if (g_cfg->no_stream) {
            char *resp = http_request(&g_base, "POST", path, payload.s);
            sb_free(&payload);
            if (!resp) { sb_free(&ctx.content); sb_free(&ctx.reasoning); free(final_content); return xstrdup(""); }
            const char *mp = strstr(resp, "\"message\":");
            if (mp) {
                const char *brace = strchr(mp, '{');
                char *msgobj = brace ? extract_object(brace) : NULL;
                if (msgobj) {
                    char *c = find_str_value(msgobj, "content");
                    if (c) { sb_puts(&ctx.content, c); free(c); }
                    char *r = find_str_value(msgobj, "reasoning_content");
                    if (r) {
                        sb_puts(&ctx.reasoning, r);
                        if (g_cfg->show_thinking && !g_cfg->json_mode) print_dim(r);
                        free(r);
                    }
                    const char *tp = strstr(msgobj, "\"tool_calls\":");
                    if (tp) {
                        const char *arr = strchr(tp, '[');
                        const char *p2 = arr ? arr + 1 : NULL;
                        long seq = 0;
                        while (p2) {
                            const char *b = strchr(p2, '{');
                            if (!b) break;
                            char *o = extract_object(b);
                            if (!o) break;
                            /* force sequential index if missing */
                            long ix = seq;
                            find_int_value(o, "index", &ix);
                            (void)ix;
                            parse_toolcall_object(&ctx, o);
                            /* parse_toolcall_object used slice index (absent -> 0);
                               fix: if ncalls==1 and seq>0 move slot */
                            p2 = b + (ptrdiff_t)strlen(o);
                            free(o); seq++;
                            p2 = skip_ws(p2);
                            if (*p2 == ',') { p2++; continue; }
                            break;
                        }
                        /* non-stream objects have no index: slots collapsed.
                           Rebuild by direct sequential parse below if needed. */
                        if (seq > 1 && ctx.ncalls < (size_t)seq) {
                            /* slots merged; acceptable degradation, reset properly: */
                            for (size_t i = 0; i < ctx.capcalls; i++) { free(ctx.calls[i].id); free(ctx.calls[i].name); sb_free(&ctx.calls[i].arguments); }
                            free(ctx.calls); ctx.calls = NULL; ctx.ncalls = ctx.capcalls = 0;
                            const char *p3 = arr + 1; long sidx = 0;
                            while (p3) {
                                const char *b = strchr(p3, '{');
                                if (!b) break;
                                char *o = extract_object(b);
                                if (!o) break;
                                ToolCallAcc *acc = acc_for(&ctx, sidx);
                                char *id = find_str_value(o, "id"); if (id) { free(acc->id); acc->id = id; }
                                const char *fp = strstr(o, "\"function\":");
                                const char *fb = fp ? strchr(fp, '{') : NULL;
                                char *fo = fb ? extract_object(fb) : NULL;
                                if (fo) {
                                    char *nm = find_str_value(fo, "name"); if (nm) { free(acc->name); acc->name = nm; }
                                    char *ag = find_str_value(fo, "arguments"); if (ag) { sb_puts(&acc->arguments, ag); free(ag); }
                                    free(fo);
                                }
                                p3 = b + (ptrdiff_t)strlen(o); free(o); sidx++;
                                p3 = skip_ws(p3);
                                if (*p3 == ',') { p3++; continue; }
                                break;
                            }
                        }
                    }
                    free(msgobj);
                }
            }
            {
                double v;
                if (parse_double_after(resp, "\"prompt_per_second\"", &v)) ctx.prompt_tps = v;
                if (parse_double_after(resp, "\"predicted_per_second\"", &v)) ctx.gen_tps = v;
                long lv;
                if (find_int_value(resp, "\"prompt_tokens\"", &lv)) ctx.prompt_tokens = lv;
                if (find_int_value(resp, "\"completion_tokens\"", &lv)) ctx.completion_tokens = lv;
            }
            free(resp);
            ok = true;
        } else {
            ok = http_post_stream(&g_base, path, payload.s, stream_line_cb, &ctx);
            if (!ok) {
                /* one automatic retry on transient transport failure */
                fprintf(stderr, "[beast] request failed, retrying once...\n");
                sb_free(&ctx.content); sb_init(&ctx.content);
                sb_free(&ctx.reasoning); sb_init(&ctx.reasoning);
                for (size_t i = 0; i < ctx.capcalls; i++) {
                    free(ctx.calls[i].id); free(ctx.calls[i].name);
                    sb_free(&ctx.calls[i].arguments); sb_init(&ctx.calls[i].arguments);
                    ctx.calls[i].id = NULL; ctx.calls[i].name = NULL;
                }
                ctx.ncalls = 0; ctx.thinking_open = false;
                sleep(2);
                ok = http_post_stream(&g_base, path, payload.s, stream_line_cb, &ctx);
            }
            sb_free(&payload);
            if (ctx.thinking_open) {
                if (!g_cfg->json_mode) print_dim("\n</thinking>\n");
                ctx.thinking_open = false;
            }
            if (!ok) {
                sb_free(&ctx.content); sb_free(&ctx.reasoning);
                for (size_t i = 0; i < ctx.capcalls; i++) { free(ctx.calls[i].id); free(ctx.calls[i].name); sb_free(&ctx.calls[i].arguments); }
                free(ctx.calls);
                free(final_content);
                return xstrdup("");
            }
        }

        /* update throughput EMAs from server-measured rates */
        if (ctx.prompt_tps > 0) g_tps_prompt = 0.7 * g_tps_prompt + 0.3 * ctx.prompt_tps;
        if (ctx.gen_tps > 0) g_tps_gen = 0.7 * g_tps_gen + 0.3 * ctx.gen_tps;

        /* collect tool calls, fallback to text JSON */
        bool has_calls = ctx.ncalls > 0 && ctx.calls && ctx.calls[0].name;
        char *fb_name = NULL, *fb_args = NULL;
        if (!has_calls && !g_cfg->no_tools) {
            if (fallback_tool_call(ctx.content.s, &fb_name, &fb_args))
                has_calls = true;
        }

        /* build assistant message */
        StrBuf amsg; sb_init(&amsg);
        sb_puts(&amsg, "{\"role\":\"assistant\",\"content\":");
        if (fb_name) sb_json_string(&amsg, "");
        else sb_json_string(&amsg, ctx.content.s);
        if (has_calls) {
            sb_puts(&amsg, ",\"tool_calls\":[");
            if (fb_name) {
                sb_printf(&amsg, "{\"id\":\"fallback-1\",\"type\":\"function\",\"function\":{\"name\":");
                sb_json_string(&amsg, fb_name);
                sb_puts(&amsg, ",\"arguments\":"); sb_json_string(&amsg, fb_args); sb_puts(&amsg, "}}");
            } else {
                for (size_t i = 0; i < ctx.ncalls; i++) {
                    ToolCallAcc *tc = &ctx.calls[i];
                    if (!tc->name) continue;
                    if (i) sb_putc(&amsg, ',');
                    sb_puts(&amsg, "{\"id\":"); sb_json_string(&amsg, tc->id ? tc->id : "");
                    sb_puts(&amsg, ",\"type\":\"function\",\"function\":{\"name\":");
                    sb_json_string(&amsg, tc->name);
                    sb_puts(&amsg, ",\"arguments\":");
                    sb_json_string(&amsg, tc->arguments.s ? tc->arguments.s : "{}");
                    sb_puts(&amsg, "}}");
                }
            }
            sb_putc(&amsg, ']');
        }
        sb_putc(&amsg, '}');
        sl_push(&msgs, amsg.s);
        sl_push(history, amsg.s);

        if (!g_cfg->json_mode) fputc('\n', stdout);

        if (!has_calls) {
            free(final_content);
            final_content = xstrdup(ctx.content.s);
            /* cleanup ctx */
            sb_free(&ctx.content); sb_free(&ctx.reasoning);
            for (size_t i = 0; i < ctx.capcalls; i++) { free(ctx.calls[i].id); free(ctx.calls[i].name); sb_free(&ctx.calls[i].arguments); }
            free(ctx.calls); free(fb_name); free(fb_args);
            break;
        }

        /* execute calls */
        if (fb_name) {
            if (!g_cfg->json_mode) fprintf(stderr, "\033[36m[tool] %s(%s)\033[0m\n", fb_name, fb_args);
            char *res = execute_tool(fb_name, fb_args, cwd);
            StrBuf tm; sb_init(&tm);
            sb_puts(&tm, "{\"role\":\"tool\",\"tool_call_id\":\"fallback-1\",\"content\":");
            sb_json_string(&tm, res); sb_putc(&tm, '}');
            free(res);
            sl_push(&msgs, tm.s); sl_push(history, tm.s);
        } else {
            for (size_t i = 0; i < ctx.ncalls; i++) {
                ToolCallAcc *tc = &ctx.calls[i];
                if (!tc->name) continue;
                const char *args_text = tc->arguments.s && tc->arguments.s[0] ? tc->arguments.s : "{}";
                if (!g_cfg->json_mode)
                    fprintf(stderr, "\033[36m[tool] %s(%.300s)\033[0m\n", tc->name, args_text);
                char *res = execute_tool(tc->name, args_text, cwd);
                if (!g_cfg->json_mode)
                    fprintf(stderr, "\033[2m[tool result] %.200s%s\033[0m\n", res, strlen(res) > 200 ? "..." : "");
                StrBuf tm; sb_init(&tm);
                sb_puts(&tm, "{\"role\":\"tool\",\"tool_call_id\":");
                sb_json_string(&tm, tc->id ? tc->id : "");
                sb_puts(&tm, ",\"content\":"); sb_json_string(&tm, res); sb_putc(&tm, '}');
                free(res);
                sl_push(&msgs, tm.s); sl_push(history, tm.s);
            }
        }
        sb_free(&ctx.content); sb_free(&ctx.reasoning);
        for (size_t i = 0; i < ctx.capcalls; i++) { free(ctx.calls[i].id); free(ctx.calls[i].name); sb_free(&ctx.calls[i].arguments); }
        free(ctx.calls); free(fb_name); free(fb_args);
        if (step == g_cfg->max_steps)
            fprintf(stderr, "[beast] warning: reached max steps (%d)\n", g_cfg->max_steps);
    }
    /* msgs array owns only references (system string leaks intentionally,
       message strings are owned by history) */
    free(msgs.items);
    return final_content;
}

/* ------------------------------------------------------------------ */

/* ---- recursive genesis loop -----------------------------------------
   gen g: snapshot -> model improves code (normal tool gates apply) ->
   deterministic verification (gcc + --help) -> install binary + commit,
   or rollback to previous hash and rebuild. Score s_g ∈ {0,1}. */
static char *git_run(const char *cwd, const char *args) {
    char *q = shell_single_quote(cwd);
    StrBuf b; sb_init(&b);
    sb_printf(&b, "git -c safe.directory='*' -C %s %s 2>/dev/null", q, args);
    free(q);
    char *o = popen_read(b.s); sb_free(&b);
    return o;
}
static int git_ok_cmd(const char *cwd, const char *args) {
    char *q = shell_single_quote(cwd);
    char *cmd = NULL;
    int rc = -1;
    if (asprintf(&cmd, "git -c safe.directory='*' -C %s %s >/dev/null 2>&1", q, args) >= 0) {
        rc = system(cmd); free(cmd);
    }
    free(q);
    return rc == 0;
}
static int run_genesis(const char *cwd, const char *directive) {
    StrList history = {0};
    const char *name = (g_cfg && g_cfg->genesis_name) ? g_cfg->genesis_name : "s8s8s90";
    int steps = g_cfg ? g_cfg->genesis_steps : 1;
    /* snapshot current tree as a commit (if git repo) */
    char *inside = git_run(cwd, "rev-parse --is-inside-work-tree");
    bool is_git = inside && !strcmp(inside, "true");
    free(inside);
    char *prev_hash = is_git ? git_run(cwd, "rev-parse HEAD") : xstrdup("");
    if (is_git) {
        git_ok_cmd(cwd, "add -A -- . ':!beast.next' ':!genesis-build.log'");
        char *st = git_run(cwd, "status --short");
        if (st && *st) {
            char msg[256];
            snprintf(msg, sizeof msg, "genesis[%s] snapshot pre-loop", name);
            char *qm = shell_single_quote(msg);
            StrBuf a; sb_init(&a);
            sb_printf(&a, "-c user.name=beast -c user.email=beast@localhost commit -q -m %s", qm);
            free(qm);
            git_ok_cmd(cwd, a.s); sb_free(&a);
            free(prev_hash); prev_hash = git_run(cwd, "rev-parse HEAD");
        }
        free(st);
    }
    char *logpath = obs_path("genesis.log");
    char srcpath[1024], binpath[1024], nextpath[1024], buildlog[1024];
    snprintf(srcpath, sizeof srcpath, "%s/beast.c", cwd);
    snprintf(binpath, sizeof binpath, "%s/beast", cwd);
    snprintf(nextpath, sizeof nextpath, "%s/beast.next", cwd);
    snprintf(buildlog, sizeof buildlog, "%s/genesis-build.log", cwd);
    bool has_c = access(srcpath, F_OK) == 0;
    int successes = 0;
    for (int g = 1; g <= steps; g++) {
        char *prevlog = read_text_file(logpath);
        StrBuf prompt; sb_init(&prompt);
        sb_printf(&prompt,
            "RECURSIVE GENESIS LOOP '%s' generation %d/%d in project %s.\n"
            "Make exactly ONE concrete, safe improvement to this codebase (prefer beast.c "
            "when present): read the relevant files first, edit minimally, keep it building.\n"
            "Build check (if beast.c): gcc -O2 -std=c11 -Wall -Wextra -o beast.next beast.c "
            "in the project directory. Do not rename beast.next yourself; the harness verifies "
            "compilation and installs it, or rolls back.\n", name, g, steps, cwd);
        if (directive && *directive) sb_printf(&prompt, "Operator directive: %s\n", directive);
        if (prevlog && *prevlog) {
            size_t l = strlen(prevlog);
            sb_printf(&prompt, "Previous generations log (tail):\n%s\n",
                      l > 1500 ? prevlog + l - 1500 : prevlog);
        }
        free(prevlog);
        sb_puts(&prompt, "End by summarizing: change made (or 'no change') and build status.");
        if (!g_cfg->json_mode) printf("\n=== GENESIS %s gen %d/%d ===\n", name, g, steps);
        char *answer = run_turn(&history, prompt.s, cwd);
        sb_free(&prompt);

        int score = 0;
        if (has_c) {
            char *qsrc = shell_single_quote(srcpath);
            char *qnext = shell_single_quote(nextpath);
            char *qlog = shell_single_quote(buildlog);
            StrBuf cmd; sb_init(&cmd);
            sb_printf(&cmd, "gcc -O2 -std=c11 -Wall -Wextra -o %s %s 2> %s", qnext, qsrc, qlog);
            free(qsrc); free(qnext); free(qlog);
            int rc = system(cmd.s); sb_free(&cmd);
            if (rc == 0) {
                char *qn = shell_single_quote(nextpath);
                StrBuf tc; sb_init(&tc);
                sb_printf(&tc, "%s --help >/dev/null 2>&1", qn);
                free(qn);
                score = (system(tc.s) == 0) ? 1 : 0;
                sb_free(&tc);
            }
        } else {
            score = (answer && *answer) ? 1 : 0;
        }
        /* integrity: compile success alone is not an improvement — require a
           real source diff vs prev (artifacts excluded), unless the model
           explicitly concluded "no change". Hallucinated edits score 0. */
        if (score && has_c && is_git && prev_hash && *prev_hash) {
            StrBuf da; sb_init(&da);
            sb_printf(&da, "diff --name-only %s -- . ':!beast.next' ':!genesis-build.log'", prev_hash);
            char *dn = git_run(cwd, da.s); sb_free(&da);
            bool changed = (dn && *dn);
            free(dn);
            if (!changed) {
                char *st = git_run(cwd, "status --short");
                if (st) {
                    char *save = NULL;
                    for (char *ln = strtok_r(st, "\n", &save); ln; ln = strtok_r(NULL, "\n", &save)) {
                        if (strstr(ln, "beast.next") || strstr(ln, "genesis-build.log")) continue;
                        if (*ln) { changed = true; break; }
                    }
                    free(st);
                }
            }
            if (!changed) {
                bool noop = answer && strcasestr(answer, "no change");
                if (!noop) score = 0;
            }
        }
        /* move build log out of the repo so it is never committed */
        {
            char *destlog = obs_path("genesis-build.log");
            if (rename(buildlog, destlog) != 0) unlink(buildlog);
            free(destlog);
        }
        char *commit_hash = xstrdup(prev_hash ? prev_hash : "");
        if (score) {
            if (has_c && rename(nextpath, binpath) == 0) {
                (void)chown(binpath, 0, 0);
                (void)chmod(binpath, 04755);
            }
            if (is_git) {
                git_ok_cmd(cwd, "add -A -- . ':!beast.next' ':!genesis-build.log'");
                char *st = git_run(cwd, "status --short");
                if (st && *st) {
                    char msg[256];
                    snprintf(msg, sizeof msg, "genesis[%s] gen %d verified improvement", name, g);
                    char *qm = shell_single_quote(msg);
                    StrBuf a; sb_init(&a);
                    sb_printf(&a, "-c user.name=beast -c user.email=beast@localhost commit -q -m %s", qm);
                    free(qm);
                    if (git_ok_cmd(cwd, a.s)) {
                        free(commit_hash); commit_hash = git_run(cwd, "rev-parse HEAD");
                    }
                    sb_free(&a);
                }
                free(st);
            }
            successes++;
        } else {
            /* rollback tracked files to previous hash, rebuild old binary */
            if (is_git && prev_hash && *prev_hash) {
                StrBuf a; sb_init(&a);
                sb_printf(&a, "reset --hard %s", prev_hash);
                git_ok_cmd(cwd, a.s); sb_free(&a);
            }
            unlink(nextpath);
            if (has_c) {
                char *qsrc = shell_single_quote(srcpath);
                char *qbin = shell_single_quote(binpath);
                StrBuf cmd; sb_init(&cmd);
                sb_printf(&cmd, "gcc -O2 -std=c11 -Wall -Wextra -o %s %s 2>/dev/null", qbin, qsrc);
                free(qsrc); free(qbin);
                if (system(cmd.s) == 0) { (void)chown(binpath, 0, 0); (void)chmod(binpath, 04755); }
                sb_free(&cmd);
            }
        }
        /* genesis journal + stats */
        {
            time_t t = time(NULL); struct tm tmv; localtime_r(&t, &tmv);
            char ts[32]; strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", &tmv);
            FILE *lf = fopen(logpath, "a");
            if (lf) {
                fprintf(lf, "%s\tgenesis[%s]\tgen=%d/%d\tscore=%d\tcommit=%s\tanswer_chars=%zu\n",
                        ts, name, g, steps, score, commit_hash, answer ? strlen(answer) : 0);
                fclose(lf); chown_to_ruid(logpath);
            }
            char *detail = NULL;
            if (asprintf(&detail, "gen %d/%d score=%d commit=%s", g, steps, score, commit_hash) >= 0) {
                obs_log("genesis", detail); free(detail);
            }
            stats_inc("genesis:round");
            if (score) stats_inc("genesis:success");
            stats_save();
        }
        if (!g_cfg->json_mode)
            printf("[genesis %s] gen %d score=%d commit=%.12s answer_chars=%zu\n",
                   name, g, score, commit_hash, answer ? strlen(answer) : 0);
        /* evidence on HF Space (best effort) */
        if (g_cfg->via_hf && find_hf_tool("code_review_paths")) {
            char argsbuf[512];
            snprintf(argsbuf, sizeof argsbuf,
                     "{\"paths\":[\"beast-genesis-%s-g%d-score%d\"]}", name, g, score);
            char *hr = hf_mcp_call("code_review_paths", argsbuf);
            if (!g_cfg->json_mode)
                fprintf(stderr, "[genesis] HF evidence: %.200s\n", hr ? hr : "(failed)");
            free(hr);
        }
        free(answer);
        free(prev_hash); prev_hash = commit_hash;
    }
    free(prev_hash);
    free(logpath);
    return successes;
}

static int start_server_if_needed(const char *server_cmd) {
    char **argv = NULL; size_t n = 0, cap = 0;
    if (server_cmd && *server_cmd) {
        char *copy = xstrdup(server_cmd), *save = NULL, *tok;
        for (tok = strtok_r(copy, " \t", &save); tok; tok = strtok_r(NULL, " \t", &save)) {
            if (n == cap) { cap = cap ? cap * 2 : 16; argv = xrealloc(argv, cap * sizeof(char*)); }
            argv[n++] = tok;
        }
        /* note: copy intentionally leaked (exec'd child uses it via fork copy) */
    } else {
        const char *portstr = NULL;
        static char pb[16];
        snprintf(pb, sizeof pb, "%d", g_base.port); portstr = pb;
        /* presets by magnitude: beast=131k balanced, turbo=32k big batches,
           maxctx=262144 via YaRN x2 beyond native 131072 */
        const char *preset = (g_cfg && g_cfg->preset) ? g_cfg->preset : "beast";
        const char *ctx = "131072", *batch = "2048", *ubatch = "512";
        bool yarn = false;
        if (!strcmp(preset, "turbo")) { ctx = "32768"; batch = "4096"; ubatch = "1024"; }
        else if (!strcmp(preset, "maxctx")) { ctx = "262144"; yarn = true; }
        const char *def[48]; int di = 0;
#define PUSH(x) do { def[di++] = (x); } while (0)
        PUSH(DEFAULT_SERVER_BIN); PUSH("-m"); PUSH(DEFAULT_MODEL_GGUF);
        PUSH("--host"); PUSH("127.0.0.1"); PUSH("--port"); PUSH(portstr);
        PUSH("-ngl"); PUSH("999"); PUSH("-fa"); PUSH("on");
        PUSH("-c"); PUSH(ctx); PUSH("-b"); PUSH(batch); PUSH("-ub"); PUSH(ubatch);
        if (yarn) { PUSH("--rope-scaling"); PUSH("yarn"); PUSH("--rope-scale"); PUSH("2"); }
        PUSH("-ctk"); PUSH("q4_0"); PUSH("-ctv"); PUSH("q4_0");
        PUSH("-t"); PUSH("6"); PUSH("-np"); PUSH("1"); PUSH("--jinja");
        PUSH("--alias"); PUSH(DEFAULT_MODEL);
        PUSH("--tools"); PUSH("all"); PUSH("--addons-dir"); PUSH(DEFAULT_ADDONS_DIR);
        PUSH("--webui"); PUSH("--webui-mcp-proxy"); PUSH(NULL);
#undef PUSH
        for (int i = 0; def[i]; i++) {
            if (n == cap) { cap = cap ? cap * 2 : 32; argv = xrealloc(argv, cap * sizeof(char*)); }
            argv[n++] = (char *)def[i];
        }
    }
    argv = xrealloc(argv, (n + 1) * sizeof(char*)); argv[n] = NULL;
    const char *home = getenv("HOME") ? getenv("HOME") : "/root";
    char logdir[512]; snprintf(logdir, sizeof logdir, "%s/.local/state/beast", home);
    /* mkdir -p (single level chain best effort) */
    char cmd[1024];
    snprintf(cmd, sizeof cmd, "mkdir -p %s/.local/state/beast %s/.local/state %s/.local", home, home, home);
    if (system(cmd) != 0) { /* ignore */ }
    char logpath[640]; snprintf(logpath, sizeof logpath, "%s/server.log", logdir);
    fprintf(stderr, "[beast] starting server: %s\n[beast] server log: %s\n", argv[0], logpath);
    pid_t pid = fork();
    if (pid == 0) {
        setsid();
        int lf = open(logpath, O_WRONLY | O_CREAT | O_APPEND, 0644);
        int dn = open("/dev/null", O_RDONLY);
        if (lf >= 0) { dup2(lf, STDOUT_FILENO); dup2(lf, STDERR_FILENO); }
        if (dn >= 0) dup2(dn, STDIN_FILENO);
        execvp(argv[0], argv);
        _exit(127);
    }
    if (pid < 0) return 2;
    for (int i = 0; i < 60; i++) {
        if (check_health()) { fprintf(stderr, "[beast] server is up (pid %d)\n", (int)pid); return 0; }
        int status = 0;
        if (waitpid(pid, &status, WNOHANG) == pid) {
            fprintf(stderr, "[beast] server process exited early (status %d); see %s\n", status, logpath);
            return 2;
        }
        sleep(3);
    }
    fprintf(stderr, "[beast] server did not become healthy in 180s; see %s\n", logpath);
    return 2;
}

static void print_help(void) {
    puts("beast " VERSION " — headless agent CLI for the modded llama.cpp beast server (C)\n");
    puts("Usage:");
    puts("  beast \"your prompt\"            one-shot prompt");
    puts("  beast                          interactive REPL (TTY)");
    puts("  echo \"prompt\" | beast          piped one-shot");
    puts("  beast --yolo \"do things\"       auto-approve write tools");
    puts("  beast --readonly \"only read\"   hide write tools from the model");
    puts("  beast --json \"prompt\"          machine-readable result");
    puts("  beast --start-server            spawn beast server if unreachable");
    puts("\nOptions:");
    puts("  --base-url URL        default http://127.0.0.1:8080/v1 (env BEAST_BASE_URL)");
    puts("  --tools-url URL       default derived /tools (env BEAST_TOOLS_URL)");
    puts("  --model NAME          default gemma4-beast (env BEAST_MODEL)");
    puts("  --system TEXT         override system prompt");
    puts("  --temperature F       default 0.7");
    puts("  --max-tokens N        default 8192");
    puts("  --preset NAME         beast|turbo|maxctx (server autostart magnitude)");
    puts("  --via-hf              merge HF Space Marvin MCP tools (curl) into the agent");
    puts("  --hf-url URL          default https://blacktechy-marvin-act-mcp.hf.space/mcp");
    puts("  --genesis [N]         recursive genesis loop, N generations (default 1)");
    puts("  --genesis-name NAME   genesis codename (default s8s8s90)");
    puts("  --max-steps N         tool loop steps, default 30");
    puts("  --cwd DIR             working directory for tools (default: $PWD)");
    puts("  --no-tools            plain chat without tool definitions");
    puts("  --no-stream           disable streaming");
    puts("  --show-thinking       show reasoning_content (dim)");
    puts("  --hide-thinking       hide thinking (default)");
    puts("  --json                JSON output mode (one-shot)");
    puts("  --start-server        auto-start server if health check fails");
    puts("  --server-cmd CMD      custom server command for --start-server");
    puts("  --skip-health-check   do not probe /health first");
    puts("  --no-root             do not elevate to root (default: direct root via setuid/sudo)");
    puts("  --resume              resume last REPL session from ~/.local/share/beast/last-session.json");
    puts("  -h, --help            this help");
    puts("\nREPL commands: /help /tools /status /model [name] /clear /cwd [path]");
    puts("               /yolo /thinking /save <file> /load <file> /quit /math /genesis [n]");
    puts("               /remember <fact> /memory /profile /forget");
    puts("               /observe [on|off] /observations /stats /wipe-observations");
    puts("Line continuation: end a line with \\ to add another line.");
}

/* load a saved history file (JSON array of message objects) */
static long load_history_file(const char *path, StrList *history) {
    char *txt = read_text_file(path);
    if (!txt) return -1;
    long loaded = 0;
    const char *p = txt;
    while ((p = strchr(p, '{')) != NULL) {
        char *obj = extract_object(p);
        if (!obj) break;
        sl_push(history, obj);
        loaded++;
        p = p + strlen(obj);
        /* obj is a copy; advance original pointer by same length */
        /* (p now points into txt at the matching close+1 via obj len) */
    }
    free(txt);
    return loaded;
}
static int save_history_file(const char *path, StrList *history) {
    FILE *fh = fopen(path, "w");
    if (!fh) return -1;
    fputc('[', fh);
    for (size_t i = 0; i < history->n; i++) { if (i) fputc(',', fh); fputs(history->items[i], fh); }
    fputs("]\n", fh); fclose(fh);
    chown_to_ruid(path);
    return 0;
}

/* Formal model of beast, printed by /math with live values.
   Notation: t = turn index; H_t history; N_t counter vector;
   π_t tool policy; B(n) KV bytes for context n; T latency model. */
static void print_math(StrList *history) {
    long ctx = 131072;
    {
        char prefix[256]; snprintf(prefix, sizeof prefix, "%s", g_base.prefix);
        size_t pl = strlen(prefix);
        if (pl >= 3 && strcmp(prefix + pl - 3, "/v1") == 0) prefix[pl - 3] = 0;
        char path[512]; snprintf(path, sizeof path, "%s/slots", prefix);
        char *resp = http_request(&g_base, "GET", path, NULL);
        if (resp) { long v; if (find_int_value(resp, "\"n_ctx\"", &v) && v > 0) ctx = v; free(resp); }
    }
    double kv_bytes = 4608.0 * (double)ctx + 11796480.0; /* 4 full layers K+V q4_0 + SWA const */
    size_t hist_chars = 0;
    for (size_t i = 0; i < history->n; i++) hist_chars += strlen(history->items[i]);
    double est_in_tok = (double)hist_chars / 4.0;
    double t_est = est_in_tok / g_tps_prompt + (double)g_cfg->max_tokens / g_tps_gen;
    long tool_calls_total = 0;
    for (size_t i = 0; i < g_ncounters; i++)
        if (!strncmp(g_counters[i].key, "tool:", 5)) tool_calls_total += g_counters[i].count;
    printf(
        "BEAST FORMAL MODEL (live values)\n"
        " state      S_t = (H_t, N_t, P, M)     H=history, N=counter vector, P=profile, M=memory\n"
        " observation  e_t=(turn,tool,approve,deny,cmd,cwd,lang,hour);  N_{t+1} = N_t + Δ(e_t)\n"
        " profile    Φ(N) = (TopK_tool(N), TopK_cwd(N), A_i/D_i ratios, lang-majority) -> system prompt\n"
        " policy     π_t(tool i) = deny        if readonly ∧ write_i\n"
        "                         = auto-allow if A_i ≥ 3 ∧ D_i = 0        (learned trust)\n"
        "                         = ask        if write_i ∧ ¬yolo\n"
        "                         = allow      otherwise (read-only tools)\n"
        " context    Ctx(seq) = %ld tokens/slot (np=1);  compaction Π: |H|>180000 chars ⇒ old tool results -> 800 chars\n"
        " KV bytes   B_kv(n) = 4608·n + 11.8e6  ≈ %.1f MiB at n=%ld   (4 full-attn layers q4_0 + const SWA window)\n"
        " VRAM       V(n) ≈ W + B_kv(n),  W ≈ 3.9 GiB (weights, measured)  =>  %.2f GiB total\n"
        " latency    T(n_in,n_out) = n_in/R_pre + n_out/R_gen\n"
        " rates      R_pre = %.0f tok/s, R_gen = %.1f tok/s   (EMA α=0.3 over server timings)\n"
        " estimate   current history ≈ %.0f tok in  =>  T ≈ %.1f s for %d out-tok (worst case)\n"
        " counters   turns=%ld  tool_calls=%ld  history_msgs=%zu  history_chars=%zu\n"
        " magnitudes ctx 2^15 -> 2^17 (32768->131072)  batch 2^11  KV q4: 4.5 KiB/tok vs f16 36 KiB/tok (×1/8)\n"
        "            tool buffers ≤ 2^25 B (32 MiB)  context window = model-native max, physics = VRAM 8 GiB\n",
        ctx, kv_bytes / 1048576.0, ctx,
        (3.9 * 1073741824.0 + kv_bytes) / 1073741824.0,
        g_tps_prompt, g_tps_gen, est_in_tok, t_est, g_cfg->max_tokens,
        stat_get("turn"), tool_calls_total, history->n, hist_chars);
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    /* root by default (setuid binary or sudo re-exec); --no-root opts out */
    {
        bool no_root = false;
        for (int i = 1; i < argc; i++)
            if (!strcmp(argv[i], "--no-root")) no_root = true;
        root_elevation(argc, argv, no_root);
    }
    Config cfg = {0};
    cfg.base_url = xstrdup(getenv("BEAST_BASE_URL") ? getenv("BEAST_BASE_URL") : DEFAULT_BASE_URL);
    cfg.tools_url_str = getenv("BEAST_TOOLS_URL") ? xstrdup(getenv("BEAST_TOOLS_URL")) : NULL;
    cfg.model = xstrdup(getenv("BEAST_MODEL") ? getenv("BEAST_MODEL") : DEFAULT_MODEL);
    cfg.preset = xstrdup("beast");
    cfg.hf_url = xstrdup(getenv("BEAST_HF_URL") ? getenv("BEAST_HF_URL")
                                                : "https://blacktechy-marvin-act-mcp.hf.space/mcp");
    cfg.genesis_name = xstrdup("s8s8s90");
    cfg.temperature = 0.7; cfg.max_tokens = 8192; cfg.max_steps = 30;
    char cwdbuf[4096];
    cfg.cwd = xstrdup(getcwd(cwdbuf, sizeof cwdbuf) ? cwdbuf : ".");
    bool show_thinking = false, hide_thinking = false;

    char *prompt_parts = NULL; size_t prompt_len = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) { print_help(); return 0; }
        else if (!strcmp(a, "--base-url") && i + 1 < argc) { free(cfg.base_url); cfg.base_url = xstrdup(argv[++i]); }
        else if (!strcmp(a, "--tools-url") && i + 1 < argc) { free(cfg.tools_url_str); cfg.tools_url_str = xstrdup(argv[++i]); }
        else if (!strcmp(a, "--model") && i + 1 < argc) { free(cfg.model); cfg.model = xstrdup(argv[++i]); }
        else if (!strcmp(a, "--preset") && i + 1 < argc) { free(cfg.preset); cfg.preset = xstrdup(argv[++i]); }
        else if (!strcmp(a, "--system") && i + 1 < argc) { cfg.system = xstrdup(argv[++i]); }
        else if (!strcmp(a, "--temperature") && i + 1 < argc) cfg.temperature = atof(argv[++i]);
        else if (!strcmp(a, "--max-tokens") && i + 1 < argc) cfg.max_tokens = atoi(argv[++i]);
        else if (!strcmp(a, "--max-steps") && i + 1 < argc) cfg.max_steps = atoi(argv[++i]);
        else if (!strcmp(a, "--cwd") && i + 1 < argc) { free(cfg.cwd); cfg.cwd = xstrdup(argv[++i]); }
        else if (!strcmp(a, "--via-hf")) cfg.via_hf = true;
        else if (!strcmp(a, "--hf-url") && i + 1 < argc) { free(cfg.hf_url); cfg.hf_url = xstrdup(argv[++i]); }
        else if (!strcmp(a, "--genesis-name") && i + 1 < argc) { free(cfg.genesis_name); cfg.genesis_name = xstrdup(argv[++i]); }
        else if (!strcmp(a, "--genesis")) {
            cfg.genesis_steps = 1;
            if (i + 1 < argc && isdigit((unsigned char)argv[i + 1][0]))
                cfg.genesis_steps = atoi(argv[++i]);
            if (cfg.genesis_steps < 1) cfg.genesis_steps = 1;
        }
        else if (!strcmp(a, "--no-root")) cfg.no_root = true;
        else if (!strcmp(a, "--resume")) cfg.resume = true;
        else if (!strcmp(a, "--yolo")) cfg.yolo = true;
        else if (!strcmp(a, "--readonly")) cfg.readonly = true;
        else if (!strcmp(a, "--no-tools")) cfg.no_tools = true;
        else if (!strcmp(a, "--no-stream")) cfg.no_stream = true;
        else if (!strcmp(a, "--show-thinking") || !strcmp(a, "--exp-thinking")) show_thinking = true;
        else if (!strcmp(a, "--hide-thinking")) hide_thinking = true;
        else if (!strcmp(a, "--json")) cfg.json_mode = true;
        else if (!strcmp(a, "--start-server")) cfg.start_server = true;
        else if (!strcmp(a, "--server-cmd") && i + 1 < argc) cfg.server_cmd = xstrdup(argv[++i]);
        else if (!strcmp(a, "--skip-health-check")) cfg.skip_health = true;
        else if (!strncmp(a, "--", 2)) {
            fprintf(stderr, "[beast] unknown option: %s (see --help)\n", a);
            return 2;
        } else {
            size_t add = strlen(a) + 1;
            prompt_parts = xrealloc(prompt_parts, prompt_len + add + 1);
            if (prompt_len) prompt_parts[prompt_len++] = ' ';
            memcpy(prompt_parts + prompt_len, a, strlen(a));
            prompt_len += strlen(a);
            prompt_parts[prompt_len] = 0;
        }
    }
    cfg.show_thinking = show_thinking && !hide_thinking;
    g_cfg = &cfg;
    g_config_json = cfg.json_mode;
    init_observation();
    g_color = isatty(STDOUT_FILENO) && !cfg.json_mode;

    if (!parse_url(cfg.base_url, &g_base)) {
        fprintf(stderr, "[beast] invalid --base-url: %s\n", cfg.base_url);
        return 2;
    }
    if (cfg.tools_url_str) {
        if (!parse_url(cfg.tools_url_str, &g_tools_url)) {
            fprintf(stderr, "[beast] invalid --tools-url: %s\n", cfg.tools_url_str);
            return 2;
        }
    } else {
        g_tools_url = g_base;
        /* strip trailing /v1 from prefix for tools path */
        char *tp = g_tools_url.prefix;
        size_t pl = strlen(tp);
        if (pl >= 3 && strcmp(tp + pl - 3, "/v1") == 0) tp[pl - 3] = 0;
        /* append /tools below when building path */
    }

    if (!cfg.skip_health && !check_health()) {
        if (cfg.start_server) {
            int rc = start_server_if_needed(cfg.server_cmd);
            if (rc != 0) return rc;
        } else {
            fprintf(stderr, "[beast] server not reachable at http://%s:%d\n", g_base.host, g_base.port);
            fprintf(stderr, "[beast] start with --start-server or manually:\n");
            fprintf(stderr, "  %s -m %s --host 127.0.0.1 --port %d -ngl 999 -fa on -c 131072 "
                            "-ctk q4_0 -ctv q4_0 -np 1 --jinja --alias %s --tools all "
                            "--addons-dir %s --webui --webui-mcp-proxy\n",
                    DEFAULT_SERVER_BIN, DEFAULT_MODEL_GGUF, g_base.port, DEFAULT_MODEL, DEFAULT_ADDONS_DIR);
            return 2;
        }
    }

    /* tools path for fetch/execute: prefix + (/tools appended if derived) */
    char tools_path[240];
    if (cfg.tools_url_str) {
        snprintf(tools_path, sizeof tools_path, "%s", g_tools_url.prefix[0] ? g_tools_url.prefix : "/tools");
    } else {
        snprintf(tools_path, sizeof tools_path, "%s/tools", g_tools_url.prefix);
    }
    /* fetch_tools/http paths use g_tools_url.prefix directly; normalize:
       when derived, set prefix to full tools path */
    if (!cfg.tools_url_str) {
        snprintf(g_tools_url.prefix, sizeof g_tools_url.prefix, "%s", tools_path);
    }
    fetch_tools();
    if (cfg.via_hf) hf_fetch_tools();

    /* one-shot? explicit prompt or piped stdin */
    char *piped = NULL;
    if (!isatty(STDIN_FILENO)) {
        StrBuf b; sb_init(&b);
        char buf[8192]; ssize_t n;
        while ((n = fread(buf, 1, sizeof buf, stdin)) > 0) sb_putsn(&b, buf, (size_t)n);
        piped = b.s;
        /* trim trailing whitespace */
        size_t l = strlen(piped);
        while (l && isspace((unsigned char)piped[l - 1])) piped[--l] = 0;
        if (!*piped) { free(piped); piped = NULL; }
    }
    const char *one_shot = NULL;
    char *combined = NULL;
    if (prompt_parts && piped) {
        StrBuf b; sb_init(&b); sb_puts(&b, prompt_parts); sb_putc(&b, '\n'); sb_puts(&b, piped);
        combined = b.s; one_shot = combined;
    } else if (prompt_parts) one_shot = prompt_parts;
    else if (piped) one_shot = piped;

    if (cfg.genesis_steps > 0) {
        int ok = run_genesis(cfg.cwd, one_shot ? one_shot : NULL);
        return ok > 0 ? 0 : 3;
    }

    if (one_shot) {
        StrList history = {0};
        char *answer = run_turn(&history, one_shot, cfg.cwd);
        if (cfg.json_mode) {
            StrBuf out; sb_init(&out);
            sb_puts(&out, "{\"answer\":"); sb_json_string(&out, answer);
            sb_puts(&out, ",\"model\":"); sb_json_string(&out, cfg.model);
            sb_puts(&out, ",\"tool_calls\":[");
            for (size_t i = 0; i < g_events.n; i++) { if (i) sb_putc(&out, ','); sb_puts(&out, g_events.items[i]); }
            sb_puts(&out, "]}");
            puts(out.s); sb_free(&out);
        }
        free(answer);
        return 0;
    }

    /* REPL */
    printf("beast %s — model %s @ %s (C, no TUI)\n", VERSION, cfg.model, cfg.base_url);
    printf("tools: %zu loaded (%s)  cwd: %s\n", g_ntools,
           cfg.readonly ? "READONLY" : cfg.yolo ? "YOLO" : "ask-write", cfg.cwd);
    printf("running as uid=%d euid=%d (%s), observation %s\n",
           (int)getuid(), (int)geteuid(), geteuid() == 0 ? "ROOT" : "user",
           g_observe ? "on" : "off");
    printf("Type /help for commands. Ctrl-C cancels a turn, /quit exits.\n");
    StrList history = {0};
    if (cfg.resume) {
        char *lp = obs_path("last-session.json");
        long n = load_history_file(lp, &history);
        if (n > 0) printf("[resumed %ld messages from last session]\n", n);
        free(lp);
    }
    char *line = NULL; size_t linecap = 0;
    while (true) {
        fputs("\n> ", stdout); fflush(stdout);
        ssize_t r = getline(&line, &linecap, stdin);
        if (r < 0) { fputc('\n', stdout); break; }
        while (r > 0 && (line[r - 1] == '\n' || line[r - 1] == '\r')) line[--r] = 0;
        while (r > 0 && line[r - 1] == '\\') {
            line[--r] = 0;
            fputs("... ", stdout); fflush(stdout);
            char *cont = NULL; size_t ccap = 0;
            ssize_t r2 = getline(&cont, &ccap, stdin);
            if (r2 < 0) { free(cont); break; }
            while (r2 > 0 && (cont[r2 - 1] == '\n' || cont[r2 - 1] == '\r')) cont[--r2] = 0;
            StrBuf nb; sb_init(&nb); sb_puts(&nb, line); sb_putc(&nb, '\n'); sb_puts(&nb, cont);
            free(cont); free(line); line = nb.s; linecap = nb.cap; r = (ssize_t)strlen(line);
        }
        char *p = line; while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) continue;
        if (*p == '/') {
            char cmd[64]; int ci = 0;
            const char *s = p + 1;
            while (*s && !isspace((unsigned char)*s) && ci < 63) cmd[ci++] = *s++;
            cmd[ci] = 0;
            while (*s && isspace((unsigned char)*s)) s++;
            const char *arg = s;
            { char *ck = NULL; if (asprintf(&ck, "cmd:/%s", cmd) >= 0) { stats_inc(ck); free(ck); } stats_save(); }
            if (!strcmp(cmd, "quit") || !strcmp(cmd, "exit")) break;
            else if (!strcmp(cmd, "help")) print_help();
            else if (!strcmp(cmd, "clear")) {
                for (size_t i = 0; i < history.n; i++) free(history.items[i]);
                history.n = 0; puts("[history cleared]");
            } else if (!strcmp(cmd, "tools")) {
                for (size_t i = 0; i < g_ntools; i++) {
                    bool active = !(cfg.readonly && g_tools[i].write);
                    printf("  [%s] %-24s %s %s\n", active ? "on " : "off",
                           g_tools[i].name, g_tools[i].write ? "WRITE" : "read ",
                           g_tools[i].type);
                }
            } else if (!strcmp(cmd, "status")) {
                printf("server: %s  model=%s  cwd=%s  history=%zu msgs  uid=%d euid=%d (%s)  tps prefill/gen=%.0f/%.1f\n",
                       check_health() ? "OK" : "DOWN", cfg.model, cfg.cwd, history.n,
                       (int)getuid(), (int)geteuid(), geteuid() == 0 ? "ROOT" : "user",
                       g_tps_prompt, g_tps_gen);
            } else if (!strcmp(cmd, "model")) {
                if (*arg) { free(cfg.model); cfg.model = xstrdup(arg); printf("[model -> %s]\n", arg); }
                else printf("[model = %s]\n", cfg.model);
            } else if (!strcmp(cmd, "yolo")) {
                cfg.yolo = !cfg.yolo; printf("[yolo = %s]\n", cfg.yolo ? "on" : "off");
            } else if (!strcmp(cmd, "thinking")) {
                cfg.show_thinking = !cfg.show_thinking;
                printf("[thinking = %s]\n", cfg.show_thinking ? "on" : "off");
            } else if (!strcmp(cmd, "cwd")) {
                if (*arg) {
                    char *exp = xstrdup(arg);
                    if (exp[0] == '~') {
                        const char *home = getenv("HOME") ? getenv("HOME") : "";
                        StrBuf nb; sb_init(&nb); sb_puts(&nb, home); sb_puts(&nb, exp + 1);
                        free(exp); exp = nb.s;
                    }
                    char *rp = realpath(exp, NULL);
                    free(cfg.cwd); cfg.cwd = rp ? rp : xstrdup(exp); free(exp);
                }
                printf("[cwd = %s]\n", cfg.cwd);
            } else if (!strcmp(cmd, "save")) {
                if (*arg) {
                    FILE *fh = fopen(arg, "w");
                    if (fh) {
                        fputc('[', fh);
                        for (size_t i = 0; i < history.n; i++) { if (i) fputc(',', fh); fputs(history.items[i], fh); }
                        fputs("]\n", fh); fclose(fh);
                        printf("[saved %zu messages to %s]\n", history.n, arg);
                    }
                }
            } else if (!strcmp(cmd, "load")) {
                if (*arg) {
                    long n = load_history_file(arg, &history);
                    if (n >= 0) printf("[loaded %ld messages from %s]\n", n, arg);
                    else printf("[load failed: %s]\n", arg);
                }
            } else if (!strcmp(cmd, "remember")) {
                if (*arg) {
                    char *pp = NULL, *mp = NULL;
                    ensure_beast_files(&pp, &mp); free(pp);
                    FILE *fh = fopen(mp, "a");
                    if (fh) { fprintf(fh, "- %s\n", arg); fclose(fh); chown_to_ruid(mp); }
                    free(mp);
                    printf("[remembered]\n");
                    obs_log("remember", arg);
                }
            } else if (!strcmp(cmd, "memory")) {
                char *pp = NULL, *mp = NULL; ensure_beast_files(&pp, &mp); free(pp);
                char *txt = read_text_file(mp); free(mp);
                printf("%s", txt ? txt : "(no memory file yet)\n"); free(txt);
            } else if (!strcmp(cmd, "profile")) {
                char *pp = NULL, *mp = NULL; ensure_beast_files(&pp, &mp); free(mp);
                char *txt = read_text_file(pp); free(pp);
                printf("%s", txt ? txt : "(no profile yet)\n"); free(txt);
            } else if (!strcmp(cmd, "forget")) {
                char *pp = NULL, *mp = NULL; ensure_beast_files(&pp, &mp); free(pp);
                FILE *fh = fopen(mp, "w");
                if (fh) { fputs("# Beast long-term memory (cleared by /forget)\n", fh); fclose(fh); chown_to_ruid(mp); }
                free(mp);
                puts("[memory cleared (profile kept)]");
            } else if (!strcmp(cmd, "observe")) {
                if (!strcmp(arg, "off")) { g_observe = false; puts("[observation OFF — nothing is logged]"); }
                else if (!strcmp(arg, "on")) { g_observe = true; puts("[observation ON]"); obs_log("observe_on", "re-enabled"); }
                else printf("[observation %s] journal: ~/.local/share/beast/observations.log\n", g_observe ? "ON" : "OFF");
            } else if (!strcmp(cmd, "observations") || !strcmp(cmd, "stats")) {
                char *prof = derived_profile();
                printf("observed profile: %s\n", *prof ? prof : "(nothing observed yet)");
                free(prof);
                printf("uid=%d euid=%d (root=%s)  observe=%s\n",
                       (int)getuid(), (int)geteuid(), geteuid() == 0 ? "yes" : "no",
                       g_observe ? "on" : "off");
                char *op = obs_path("observations.log");
                char *txt = read_text_file(op); free(op);
                if (txt) {
                    /* print last 25 lines */
                    int lines = 0; for (const char *q = txt; *q; q++) if (*q == '\n') lines++;
                    int skip = lines > 25 ? lines - 25 : 0;
                    const char *q = txt;
                    for (int i = 0; i < skip; i++) { const char *nl = strchr(q, '\n'); if (!nl) break; q = nl + 1; }
                    fputs(q, stdout);
                    free(txt);
                } else puts("(no observation journal yet)");
            } else if (!strcmp(cmd, "genesis")) {
                int n = 1;
                const char *directive = NULL;
                if (*arg && isdigit((unsigned char)*arg)) { n = atoi(arg); if (n < 1) n = 1; }
                else if (*arg) directive = arg;
                int saved_steps = cfg.genesis_steps;
                cfg.genesis_steps = n;
                run_genesis(cfg.cwd, directive);
                cfg.genesis_steps = saved_steps;
            } else if (!strcmp(cmd, "math")) {
                print_math(&history);
            } else if (!strcmp(cmd, "wipe-observations")) {
                char *op = obs_path("observations.log"); unlink(op); free(op);
                char *sp = obs_path("stats.tsv"); unlink(sp); free(sp);
                for (size_t i = 0; i < g_ncounters; i++) free(g_counters[i].key);
                g_ncounters = 0;
                puts("[observations + stats wiped local journal deleted]");
            } else {
                printf("unknown command: /%s (try /help)\n", cmd);
            }
            continue;
        }
        /* signal so Ctrl-C during a turn aborts the read loop via error
           paths; getline/run_turn here run in-process: catch by checking
           after turn. Simple approach: turn runs to completion. */
        char *ans = run_turn(&history, p, cfg.cwd);
        free(ans);
    }
    if (history.n > 0) {
        char *lp = obs_path("last-session.json");
        if (save_history_file(lp, &history) == 0)
            printf("[session autosaved: %zu messages -> ~/.local/share/beast/last-session.json (use --resume)]\n", history.n);
        free(lp);
    }
    stats_save();
    free(line);
    return 0;
}
