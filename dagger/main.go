// Dagger pipeline for the vial classifier: tests, training and image build.
package main
 
import (
	"context"
	"fmt"
	"strconv"
	"strings"
 
	"dagger/vial-pipeline/internal/dagger"
)
 
type VialPipeline struct{}
 
// Python container with the project installed (CPU-only PyTorch)
func (m *VialPipeline) base(source *dagger.Directory) *dagger.Container {
	return dag.Container().
		From("python:3.13-slim").
		WithMountedCache("/root/.cache/pip", dag.CacheVolume("pip-cache")).
		WithDirectory("/src", source).
		WithWorkdir("/src").
		WithExec([]string{
			"pip", "install", "-e", ".[dev]",
			"--extra-index-url", "https://download.pytorch.org/whl/cpu",
		})
}
 
// Runs training, promotion and export, and returns the container so that the
// callers can read whichever outputs they need.
func (m *VialPipeline) trained(source *dagger.Directory, epochs int) *dagger.Container {
	return m.base(source).
		WithEnvVariable("VIAL_NUM_EPOCHS", strconv.Itoa(epochs)).
		// .git is excluded from the container, so tell DVC not to look for it
		WithExec([]string{"dvc", "config", "--local", "core.no_scm", "true"}).
		WithExec([]string{"python", "-m", "vial_classifier.train"}).
		WithExec([]string{"python", "-m", "vial_classifier.registry", "promote"}).
		WithExec([]string{"python", "-m", "vial_classifier.registry", "export"}).
		WithExec([]string{"python", "-m", "vial_classifier.registry", "export-pkl"})
}
 
// Runs the unit tests with pytest
func (m *VialPipeline) Test(
	ctx context.Context,
	// +defaultPath="/"
	// +ignore=[".git", "data/images/raw", "data/images/metadata.csv", "data/test/metadata.csv", "data/test/*.jpg", "artifacts", "models", "mlflow-state", "**/__pycache__", ".venv*"]
	source *dagger.Directory,
) (string, error) {
	return m.base(source).
		WithExec([]string{"python", "-m", "pytest", "-v"}).
		Stdout(ctx)
}
 
// Trains the model, promotes the best run and returns the exported model folder
func (m *VialPipeline) Train(
	// +defaultPath="/"
	// +ignore=[".git", "data/images/raw", "data/images/metadata.csv", "data/test/metadata.csv", "data/test/*.jpg", "artifacts", "models", "mlflow-state", "**/__pycache__", ".venv*"]
	source *dagger.Directory,
	// Number of training epochs
	// +default=20
	epochs int,
) *dagger.Directory {
	return m.trained(source, epochs).Directory("/src/models")
}
 
// Same as Train, but returns everything the serving image needs: the exported
// model (models/) and the drift baseline (artifacts/).
func (m *VialPipeline) Release(
	// +defaultPath="/"
	// +ignore=[".git", "data/images/raw", "data/images/metadata.csv", "data/test/metadata.csv", "data/test/*.jpg", "artifacts", "models", "mlflow-state", "**/__pycache__", ".venv*"]
	source *dagger.Directory,
	// Number of training epochs
	// +default=20
	epochs int,
) *dagger.Directory {
	ctr := m.trained(source, epochs)
	return dag.Directory().
		WithDirectory("models", ctr.Directory("/src/models")).
		WithFile("artifacts/drift_baseline_stats.json",
			ctr.File("/src/artifacts/drift_baseline_stats.json"))
}
 
// Builds the serving image from the repository's Dockerfile, with the output
// of Release added to the build context.
func (m *VialPipeline) Image(
	// +defaultPath="/"
	// +ignore=[".git", "data", "artifacts", "models", "mlflow-state", "out", "tests", "notebooks", "**/__pycache__", ".venv*"]
	source *dagger.Directory,
	// Output of the release function
	release *dagger.Directory,
	// Target platform. Azure Container Apps runs linux/amd64; use linux/arm64
	// for a faster local test on Apple Silicon (never publish that one).
	// +default="linux/amd64"
	platform string,
) *dagger.Container {
	buildContext := source.
		WithDirectory("models", release.Directory("models")).
		WithDirectory("artifacts", release.Directory("artifacts"))
 
	return buildContext.DockerBuild(dagger.DirectoryDockerBuildOpts{
		Platform: dagger.Platform(platform),
	})
}
 
// Builds the image and pushes it to a container registry (made for GitHub
// Container Registry, from where Azure Container Apps pulls it). Returns the
// published image reference.
func (m *VialPipeline) Publish(
	ctx context.Context,
	// +defaultPath="/"
	// +ignore=[".git", "data", "artifacts", "models", "mlflow-state", "out", "tests", "notebooks", "**/__pycache__", ".venv*"]
	source *dagger.Directory,
	// Output of the release function
	release *dagger.Directory,
	// Full image address, e.g. ghcr.io/<owner-lowercase>/model-serve:<tag>
	address string,
	// Registry username (ghcr.io: your GitHub username)
	username string,
	// Registry password (ghcr.io: a token with packages:write, e.g. GITHUB_TOKEN)
	password *dagger.Secret,
	// Target platform; Azure Container Apps runs linux/amd64
	// +default="linux/amd64"
	platform string,
	// Repository URL, links the ghcr.io package to the GitHub repository
	// +optional
	repoURL string,
) (string, error) {
	if !strings.Contains(address, "/") {
		return "", fmt.Errorf("address %q must look like <registry-host>/<owner>/<name>:<tag>", address)
	}
	registry := strings.SplitN(address, "/", 2)[0]
 
	image := m.Image(source, release, platform)
	if repoURL != "" {
		image = image.WithLabel("org.opencontainers.image.source", repoURL)
	}
	return image.
		WithRegistryAuth(registry, username, password).
		Publish(ctx, address)
}