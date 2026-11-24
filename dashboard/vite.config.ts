import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Connect, type Plugin } from "vite";

function createStaticMountMiddleware(): Connect.NextHandleFunction {
  const repoRoot = path.resolve(__dirname, "..");
  const mounts: Record<string, string> = {
    "/runs/": path.join(repoRoot, "runs"),
    "/dataset_05/": path.join(repoRoot, "dataset_05"),
  };
  return (req, res, next) => {
    const reqPath = (req.url ?? "").split("?")[0];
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
            ? "text/csv"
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
