/* Fjotur.app's program. It runs the command it is given (argv[1] onwards) as its child, so that macOS counts what that
   command does, its connections on the local network above all, as Fjotur's, and asks about "Fjotur". The permission
   follows the app's bundle id, not this file: it can change, and the app can move, without macOS asking again. It passes
   on the signals launchd stops it with, and ends as its child ends.

   macOS judges a look-up of a name on the local network (``something.local``) by the program that asks, not by the app
   it runs in: Python, run inside this app, may connect to the other machines but not find them by name. So the
   command is given FJOTUR_APP, this program's path, and ``Fjotur --resolve NAME`` looks a name up as Fjotur, printing
   each address it has, one a line (``names.py``).

   The built file beside it is what is installed (most Macs have no compiler), built on macOS with:
       clang -Os -arch arm64 -arch x86_64 -mmacosx-version-min=11.0 -o Fjotur launcher.c */
#include <arpa/inet.h>
#include <errno.h>
#include <mach-o/dyld.h>
#include <netdb.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

extern char **environ;
static volatile pid_t child = 0;

static void pass_on(int signal_number) {
    if (child > 0) kill(child, signal_number);
}

static int resolve(const char *name) {
    struct addrinfo hints = {0}, *found, *each;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    int failed = getaddrinfo(name, 0, &hints, &found);
    if (failed) {
        fprintf(stderr, "Fjotur: %s: %s\n", name, gai_strerror(failed));
        return 1;
    }
    for (each = found; each; each = each->ai_next) {
        char text[INET6_ADDRSTRLEN];
        void *at = each->ai_family == AF_INET ? (void *)&((struct sockaddr_in *)each->ai_addr)->sin_addr
                                              : (void *)&((struct sockaddr_in6 *)each->ai_addr)->sin6_addr;
        if (inet_ntop(each->ai_family, at, text, sizeof text)) printf("%s\n", text);
    }
    freeaddrinfo(found);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--resolve") == 0) return resolve(argv[2]);
    if (argc < 2) {
        fprintf(stderr, "usage: Fjotur PROGRAM [ARGUMENT...] | Fjotur --resolve NAME\n");
        return 2;
    }
    char self[4096];
    uint32_t size = sizeof self;
    if (_NSGetExecutablePath(self, &size) == 0) setenv("FJOTUR_APP", self, 1);
    struct sigaction on = {0};
    on.sa_handler = pass_on;
    sigemptyset(&on.sa_mask);
    sigaction(SIGTERM, &on, 0);
    sigaction(SIGINT, &on, 0);
    sigaction(SIGHUP, &on, 0);
    pid_t pid;
    int failed = posix_spawn(&pid, argv[1], 0, 0, argv + 1, environ);
    if (failed) {
        fprintf(stderr, "Fjotur: cannot start %s: %s\n", argv[1], strerror(failed));
        return 127;
    }
    child = pid;
    int status;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return 1;
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return 1;
}
