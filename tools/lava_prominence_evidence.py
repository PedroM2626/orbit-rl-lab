"""Check archived source-based lava actor evidence and current imported actors."""
import hashlib
import json
from pathlib import Path
import zipfile


def measured_fields(actor):
    """The actor without what source rail coordinates (7fca277) changed after this report."""
    spec={k:v for k,v in actor['lava_prominence'].items() if k not in ('rail_frames','source_fire')}
    return {**{k:v for k,v in actor.items() if k!='source'},'lava_prominence':spec}


def evidence_errors(root, report):
    root=Path(root)
    errors=[]
    path=root/report['source_archive']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=report['source_archive_sha256']:
        errors.append('Lava-prominence source archive changed')
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            errors.append('Lava-prominence source archive is corrupt')
        for name,digest in report['archive_sha256'].items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=digest:
                errors.append(f'Lava-prominence archived input changed: {name}')
        probe=json.loads(archive.read('evidence/probe.json'))
        updates=json.loads(archive.read('evidence/level-updates.json'))
        if probe!=report['probe'] or updates!=report['level_updates']:
            errors.append('Lava-prominence measurements differ from their archive')
        previous=json.loads(archive.read('evidence/previous-center-failure.json'))
        grid=json.loads(archive.read('evidence/center-clock-sync-grid.json'))
        controls=json.loads(archive.read('evidence/current-center-sequence.json'))
        full=json.loads(archive.read('evidence/center-full-start-controls.json'))
        if previous['successes']!=0 or previous['episodes']!=8 or previous['native_sha256']!=report['native_sha256'] or any(r['steps']!=2143 for r in previous['results']):
            errors.append('Lava-prominence prior Center failure evidence changed')
        cells=grid['results']
        repair=report['center_repair']
        if len(cells)!=15 or len({tuple(r['spec']) for r in cells})!=15 or sum(r['success'] for r in cells)!=3:
            errors.append('Lava-prominence Center synchronization grid is incomplete')
        if repair!={'previous_successes':0,'previous_episodes':8,'previous_terminal_control':2143,'synchronization_cells':15,'synchronization_successes':3,'new_steps':10688}:
            errors.append('Lava-prominence Center repair summary changed')
        if not full['validated_native_success'] or not full['last_state']['success'] or full['last_state']['stars']!=0 or controls['controls']!=full['controls'] or len(controls['controls'])!=10688 or controls['steps']!=10688:
            errors.append('Lava-prominence repaired full-start controls are incomplete')
        accepted=0
        for name in ('course_sequences','ttc_random_clock_plans','nonterminal_collections'):
            for row in json.loads(archive.read(f'evidence/{name}.json'))['results']:
                count=row.get('accepted_episodes',row.get('successes'))
                if count!=row['episodes'] or row['native_sha256']!=report['native_sha256']:
                    errors.append('Lava-prominence archived replay failed or used another native')
                accepted+=count
                if row['sequence']=='examples/sequences/center_course_before_bowser.json' and (count!=8 or not row['expected_steps_match']):
                    errors.append('Lava-prominence repaired Center recording did not pass eight raw replays')
        if accepted!=240 or report['canonical_replay_episodes']!=accepted:
            errors.append('Lava-prominence replay grid is incomplete')
        for row in probe['results']:
            for tag in ('before','after'):
                name='fixtures/'+Path(row[tag]['fixture']).name
                if hashlib.sha256(archive.read(name)).hexdigest()!=row[tag]['fixture_sha256']:
                    errors.append('Lava-prominence fixture fingerprint mismatch')
    cases={r['case']:r for r in report['probe']['results']}
    if not report.get('complete') or len(cases)!=2 or set(cases)!={'hidden_wait_damage','rail_cycle'}:
        return [*errors,'Lava-prominence probe cases are incomplete']
    if report['probe']['after_native_sha256']!=report['native_sha256'] or report['probe']['before_native_sha256']==report['native_sha256']:
        errors.append('Lava-prominence native provenance mismatch')
    for name,row in cases.items():
        expected=[0,1,3] if name=='hidden_wait_damage' else [0,1,46,47,54,55,59,67,68]
        for tag in ('before','after'):
            if [s['control'] for s in row[tag]['samples']]!=expected or not row[tag]['snapshot_restore_and_replay_match']:
                errors.append('Lava-prominence phases or snapshot checks are incomplete')
        if any(s['render_mean_absolute_error']>=1 for s in row['after']['samples']):
            errors.append('Lava-prominence native/Python render mismatch')
    hidden={s['control']:s for s in cases['hidden_wait_damage']['after']['samples']}
    before={s['control']:s for s in cases['hidden_wait_damage']['before']['samples']}
    if 1 not in hidden or 1 not in before or hidden[1]['health']!=6 or before[1]['health']!=8 or hidden[1]['actor']['visible']:
        errors.append('Lava-prominence hidden sensor regression mismatch')
    phases=[s['actor']['phase'] for s in cases['rail_cycle']['after']['samples']]
    if phases!=['wait','sign','enter','enter','rail','rail','exit','wait','sign']:
        errors.append('Lava-prominence source phase boundary mismatch')
    updates=report['level_updates']
    center=next((r for r in updates if r['galaxy']=='KoopaBattleVs3Galaxy'),None)
    if len(updates)!=5 or center is None or center['new_actor_count']!=4 or any(not r['complete_import_unchanged'] for r in updates if r is not center):
        return [*errors,'Lava-prominence owned-disc import comparison is incomplete']
    level=json.loads((root/center['level']).read_text(encoding='utf-8-sig'))
    actors=[h for h in level['hazards'] if h['kind']=='lava_prominence']
    if [measured_fields(h) for h in actors]!=[measured_fields(h) for h in center['actors']] or len(actors)!=4 or any('course_before_bowser' not in h['variants'] for h in actors):
        errors.append('Lava-prominence current imported actor settings are stale')
    return errors
