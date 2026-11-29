#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: %s --compile {flowsim|ns3_bridge} --build-dir DIR [--jobs N]\n' "$0"
}

case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
    -c|--compile)
        case "${2:-}" in
            flowsim) script=build_flowsim.sh ;;
            ns3_bridge) script=build_ns3_bridge.sh ;;
            *)
                printf 'Unsupported build target: %s\n' "${2:-<missing>}" >&2
                usage >&2
                exit 2
                ;;
        esac
        shift 2
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec bash "$script_dir/$script" "$@"
