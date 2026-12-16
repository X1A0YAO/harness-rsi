import {registerHooks} from 'node:module';
import {createHash} from 'node:crypto';
registerHooks({load(url,context,next){
 const r=next(url,context);
 if(url.endsWith('/@earendil-works/pi-agent-core/dist/agent-loop.js'))
  process.stderr.write('LOADED '+createHash('sha256').update(r.source).digest('hex')+'\\n');
 return r;
}});
