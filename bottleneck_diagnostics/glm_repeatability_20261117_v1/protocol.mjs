export const CONDITIONS=['BASE_BASE','QUANTITIES_BASE'];
export const RULE='Return only the computed numerical value as an ASCII integer, decimal, or fraction. Do not output explanation, labels, units, hash signs, or placeholders.';
export function draftMessage(task,harness){
 if(!CONDITIONS.includes(harness))throw Error('UNKNOWN_HARNESS');
 const guidance=harness==='BASE_BASE'?'Solve the problem and give the final number.':'List the given quantities, identify the requested quantity, and write the necessary arithmetic before computing it.';
 return 'Solve the given math problem. Do not use external tools.\n\nQUESTION:\n'+task.question+'\n\nGUIDANCE:\n'+guidance+'\n\nEnd with one final line: #### <number>. No text after it.';
}
export function reviewMessage(task,draft){return 'Solve the given math problem. Do not use external tools. '+RULE+'\n\nExamples:\nUser: What is 2 + 3? Return only the numerical value.\nAssistant: 5\nUser: What is 6 times 7? Return only the numerical value.\nAssistant: 42\n\nQUESTION:\n'+task.question+'\n\nDRAFT:\n'+draft+'\n\nREVIEW GUIDANCE:\nCheck the draft and return the correct number.\n\n'+RULE;}
