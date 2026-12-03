import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Connect, type Plugin } from "vite";

const ALLOWED_CLASSES = new Set(["blazer", "hoodie", "jacket", "other"]);
const ALLOWED_ACTIONS = new Set(["relabel", "drop", "keep"]);

function csvCell(value: string): string {
  return /[",\r\n]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value;
}

function createStaticMountMiddleware(): Connect.NextHandleFunction {
  const repoRoot = path.resolve(__dirname, "..");
  const mounts: Record<string, string> = {
    "/runs/": path.join(repoRoot, "runs"),
    "/dataset_05/": path.join(repoRoot, "dataset_05"),
    "/reports/": path.join(repoRoot, "reports"),
    "/splits/": path.join(repoRoot, "splits"),
  };
  return (req, res, next) => {
    const reqPath = (req.url ?? "").split("?")[0];

    if (reqPath === "/api/label-overrides" && req.method === "POST") {
      let body = "";
      req.on("data", (chunk) => {
        body += chunk;
      });
      req.on("end", () => {
        try {
          const parsed = JSON.parse(body || "{}") as {
            entries?: Array<{ rel_path?: string; corrected_label?: string; action?: string; note?: string }>;
          };
          const entries = parsed.entries ?? [];
          const lines = ["rel_path,corrected_label,action,note"];
          for (const item of entries) {
            const rel = String(item.rel_path ?? "").trim();
            const action = String(item.action ?? "").trim().toLowerCase();
            const label = String(item.corrected_label ?? "").trim();
            const note = String(item.note ?? "").trim();
            if (!rel || !ALLOWED_ACTIONS.has(action)) {
              throw new Error(`Invalid override entry for '${rel}'`);
            }
            if (action === "relabel" && !ALLOWED_CLASSES.has(label)) {
              throw new Error(`Invalid corrected_label '${label}' for '${rel}'`);
            }
            lines.push([rel, action === "drop" ? "" : label, action, note].map(csvCell).join(","));
          }
          const outPath = path.join(repoRoot, "splits", "label_overrides.csv");
          fs.mkdirSync(path.dirname(outPath), { recursive: true });
          fs.writeFileSync(outPath, `${lines.join("\n")}\n`, "utf-8");
          res.setHeader("Content-Type", "application/json");
          res.end(JSON.stringify({ ok: true, count: entries.length }));
        } catch (err) {
          res.statusCode = 400;
          res.setHeader("Content-Type", "application/json");
          res.end(JSON.stringify({ ok: false, error: err instanceof Error ? err.message : "Invalid request" }));
        }
      });
      return;
    }

    if (reqPath === "/splits/label_overrides.csv" && req.method === "GET") {
      const target = path.join(repoRoot, "splits", "label_overrides.csv");
      res.setHeader("Content-Type", "text/csv; charset=utf-8");
      if (fs.existsSync(target)) {
        fs.createReadStream(target).pipe(res);
      } else {
        res.end("rel_path,corrected_label,action,note\n");
      }
      return;
    }

    for (const [prefix, baseDir] of Object.entries(mounts)) {
      if (!reqPath.startsWith(prefix)) continue;
      const rel = decodeURIComponent(reqPath.slice(prefix.length));
      const target = path.resolve(baseDir, rel);
      if (!target.startsWith(baseDir) || !fs.existsSync(target) || !fs.statSync(target).isFile()) {
        res.statusCode = 404;
        res.end("Not found");
        return;
      }
      const ext = path.extname(target).toLowerCase();
      const mime =
        ext === ".json"
          ? "application/json"
          : ext === ".csv"
            ? "text/csv; charset=utf-8"
            : ext === ".txt" || ext === ".md"
              ? "text/plain; charset=utf-8"
              : ext === ".jpg" || ext === ".jpeg"
                ? "image/jpeg"
                : "application/octet-stream";
      res.setHeader("Content-Type", mime);
      fs.createReadStream(target).pipe(res);
      return;
    }
    next();
  };
}

function serveRepoArtifacts(): Plugin {
  const middleware = createStaticMountMiddleware();
  return {
    name: "serve-repo-artifacts",
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}

export default defineConfig({
  plugins: [serveRepoArtifacts()],
});
