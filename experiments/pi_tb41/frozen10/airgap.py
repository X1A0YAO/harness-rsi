"""Harbor Docker provider with permanent native network_mode:none for single-container offline tasks."""
from harbor.environments.docker.docker import DockerEnvironment
from pathlib import Path
import os,json,subprocess,re
class Airgap(DockerEnvironment):
    def __init__(self,*args,**kwargs):
        extra=kwargs.get("extra_docker_compose") or []
        assert not extra or all(Path(x).resolve()==Path(__file__).with_name('offline.yaml').resolve() for x in extra)
        kwargs['extra_docker_compose']=[Path(__file__).with_name('offline.yaml')]
        super().__init__(*args,**kwargs)
        assert not self._environment_docker_compose_path.exists()
    @property
    def capabilities(self):
        return super().capabilities.model_copy(update=dict(disable_internet=True))
    async def start(self,force_build):
        assert Path(__file__).with_name('offline.yaml').read_text().strip()=="services:\n  main:\n    network_mode: none"
        assert Path(__file__).with_name('offline.yaml') in self._docker_compose_paths
        await super().start(force_build)
        cid=(await self._run_docker_compose_command(["ps","-q","main"])).stdout.strip()
        assert re.fullmatch("[a-f0-9]{12,64}",cid)
        net=subprocess.check_output(["docker","inspect","--format","{{.HostConfig.NetworkMode}}",cid],text=True).strip()
        if net!="none":raise RuntimeError("permanent isolation unavailable")
        with (Path(os.environ["PI_JOB"])/"network-check.jsonl").open("a") as f:
            print(json.dumps(dict(cid=cid,actual=net)),file=f)

