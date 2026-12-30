from __future__ import annotations

import json
import re
from typing import Any


TWS_LOG_READER = r"""
import json
import os
from pathlib import Path

def tail(path):
    try:
        with path.open('rb') as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - 131072))
            return '\n'.join(handle.read(131072).decode('utf-8', errors='replace').splitlines()[-400:])
    except OSError:
        return ''

home = Path(os.environ.get('HOME', '/tmp'))
log_dir = Path(os.environ.get('IBC_LOG_PATH', str(home / 'ibc/logs')))
try:
    candidates = sorted(log_dir.glob('ibc-*.txt'), key=lambda path: path.stat().st_mtime)
except OSError:
    candidates = []
print(json.dumps({
    'launcher': tail(Path('/tmp/ibgateway.log')),
    'ibc': tail(candidates[-1]) if candidates else '',
}))
"""


def redact_tws_logs(text: str, config: dict[str, Any], environment: list[str]) -> str:
    secrets = {
        str(value) for key, value in config.items()
        if value and any(part in key.lower() for part in ('password', 'username', 'login_id', 'login_password'))
    }
    for entry in environment:
        key, separator, value = entry.partition('=')
        if separator and value and any(part in key.lower() for part in ('password', 'username', 'login_id')):
            secrets.add(value)
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, '***')
    text = re.sub(
        r'(?im)((?:IbLoginId|IbPassword|TWS_USERNAME|TWS_PASSWORD|--user|--pw)\s*=)[^\r\n]*',
        r'\1***', text,
    )
    text = re.sub(r'(?i)(bearer\s+)[\w.\-]+', r'\1***', text)
    return text


def read_tws_logs(container: Any, config: dict[str, Any]) -> dict[str, str]:
    result = container.exec_run(['timeout', '5', 'python3', '-c', TWS_LOG_READER])
    if result.exit_code != 0:
        raise RuntimeError('TWS diagnostic reader failed')
    payload = json.loads(result.output)
    environment = container.attrs.get('Config', {}).get('Env', []) or []
    return {
        source: redact_tws_logs(str(payload.get(source) or ''), config, environment)
        for source in ('launcher', 'ibc')
    }


# IBC scrive la struttura delle finestre che non riconosce (LogStructureScope=unknown,
# LogStructureWhen=open nell'immagine twsgw): un'intestazione "Window structure for
# <tipo e titolo>; event=Opened" seguita da una riga per componente, nella forma
# "nome(classe){JLabel: testo}". E' l'unico posto in cui il testo di un dialogo di
# IB Gateway arriva fuori dal GUI.
_LOG_LINE = re.compile(r'^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}')
_STRUCTURE_HEADER = re.compile(r'Window structure for (?P<window>.+?); event=')
_TEXT_COMPONENT = re.compile(
    r'\{(?:\[Disabled\])?(?:JLabel|JOptionPane|JTextArea|JTextPane|JEditorPane): (?P<text>.*?)\}[ \t]*$',
    re.DOTALL | re.MULTILINE,
)
_UNSUPPORTED_VERSION = re.compile(r'version of the application.*?running,?\s*(?P<version>[\w.]+)?.*?no longer supported', re.I | re.S)
TWS_DIALOG_TEXT_LIMIT = 300


def _plain_text(text: str) -> str:
    text = re.sub(r'(?i)<br\s*/?>', ' ', text)
    text = re.sub(r'<[^>]+>', '', text)
    for entity, char in (('&nbsp;', ' '), ('&amp;', '&'), ('&lt;', '<'), ('&gt;', '>'), ('&quot;', '"')):
        text = text.replace(entity, char)
    return re.sub(r'\s+', ' ', text).strip()


def tws_open_dialog(logs: dict[str, str], *, include_closed: bool = False) -> dict[str, str] | None:
    """Ultimo dialogo non gestito da IBC che risulta ancora aperto, con il suo testo.

    Ritorna ``{'window', 'text', 'kind'}`` (kind: ``unsupported_version`` o
    ``message``) oppure None. Un dialogo conta come chiuso se dopo la sua
    struttura il log riporta ``event=Closed`` per la stessa finestra o un login
    completato. Con ``include_closed`` ritorna l'ultimo dialogo anche se chiuso:
    serve quando IB Gateway e' gia' uscito e si cerca il motivo.
    """
    lines = (logs.get('ibc') or logs.get('launcher') or '').splitlines()
    if not include_closed:
        # A login completato IB Gateway apre finestre informative ("Login
        # Messages"): non bloccano nulla e non vanno segnalate. Un nuovo
        # tentativo di login (riavvio automatico) riapre la finestra utile.
        last = {marker: max((i for i, line in enumerate(lines) if marker in line), default=-1)
                for marker in ('Login has completed', 'Login attempt:')}
        if last['Login has completed'] > last['Login attempt:']:
            return None
    for index in range(len(lines) - 1, -1, -1):
        header = _STRUCTURE_HEADER.search(lines[index])
        if not header:
            continue
        window = header.group('window')
        end = index + 1
        while end < len(lines) and not _LOG_LINE.match(lines[end]):
            end += 1
        if not window.startswith('dialog'):
            continue
        after = lines[end:]
        if not include_closed and any(f'detected {window}; event=Closed' in line for line in after):
            return None
        parts: list[str] = []
        for match in _TEXT_COMPONENT.finditer('\n'.join(lines[index + 1:end])):
            text = _plain_text(match.group('text'))
            if text and text not in parts:
                parts.append(text)
        text = ' '.join(parts)
        if not text:
            return None
        kind = 'unsupported_version' if _UNSUPPORTED_VERSION.search(text) else 'message'
        return {'window': window, 'text': text[:TWS_DIALOG_TEXT_LIMIT], 'kind': kind}
    return None


# IBC riconosce da solo il dialogo "Existing session detected" (lo stesso
# utente IBKR ha aperto una sessione da un'altra applicazione) e ne scrive
# solo gli eventi, senza la struttura della finestra. Finche' resta aperto IB
# Gateway non ha collegamento con IBKR: lato TWS API si vede un 1100 qualsiasi.
_SESSION_ELSEWHERE_WINDOW = 'detected dialog entitled: Existing session detected; event='
TWS_SESSION_ELSEWHERE_MESSAGE = (
    "Sessione Interactive Brokers aperta da un'altra applicazione con lo stesso utente "
    "(app IBKR, TWS o Client Portal): IB Gateway resta scollegato finche' quella sessione e' aperta. "
    "Chiudila e riconnetti."
)


def tws_session_elsewhere(logs: dict[str, str]) -> bool:
    """True se il dialogo "Existing session detected" risulta ancora aperto.

    Vale l'ultimo evento del dialogo nel log IBC: aperto (Opened, Activated,
    Focused...) finche' non compare ``event=Closed``.
    """
    lines = (logs.get('ibc') or logs.get('launcher') or '').splitlines()
    for line in reversed(lines):
        if _SESSION_ELSEWHERE_WINDOW in line:
            return not line.rstrip().endswith('event=Closed')
    return False


def tws_dialog_status(dialog: dict[str, str] | None) -> tuple[str, str] | None:
    """Fase e messaggio per l'utente a partire da un dialogo aperto di IB Gateway."""
    if not dialog:
        return None
    if dialog['kind'] == 'unsupported_version':
        version = _UNSUPPORTED_VERSION.search(dialog['text'])
        label = f" ({version.group('version').rstrip('.,')})" if version and version.group('version') else ''
        return 'error', (
            f"Interactive Brokers non accetta piu' la versione di IB Gateway installata{label}. "
            "Non dipende dalle tue credenziali: la piattaforma va aggiornata, contatta il supporto."
        )
    return 'login', f"IB Gateway mostra un messaggio da confermare: \u00ab{dialog['text']}\u00bb. Apri TWS per rispondere."


def tws_exit_message(logs: dict[str, str]) -> str:
    """Messaggio per un IB Gateway uscito prima di completare il login."""
    dialog = tws_open_dialog(logs, include_closed=True)
    if dialog and dialog['kind'] == 'unsupported_version':
        return tws_dialog_status(dialog)[1]
    message = "IB Gateway si e' chiuso prima di completare il login. Riprova la connessione."
    if dialog:
        message += f" Ultimo messaggio di IB Gateway: \u00ab{dialog['text']}\u00bb."
    return message


def tws_phase(status: str, runtime_status: str, logs: dict[str, str], *, api_ready: bool = False) -> tuple[str, str]:
    if runtime_status in {'exited', 'dead'}:
        return 'error', 'Il processo IB Gateway si e\' arrestato.'
    if status == 'connected' and runtime_status == 'running':
        return 'connected', 'Connessione Interactive Brokers pronta.'
    dialog = tws_dialog_status(tws_open_dialog(logs)) if runtime_status == 'running' else None
    if dialog and (dialog[0] == 'error' or status in {'awaiting_auth', 'error'}):
        return dialog
    if status == 'error':
        return 'error', 'Connessione non riuscita. Consulta i log per i dettagli.'
    if status == 'disconnected' and runtime_status != 'running':
        return 'stopped', 'Runtime IB Gateway non avviato.'
    if status == 'connecting' or api_ready:
        return 'gateway', 'Collegamento del gateway dati e ordini.'
    if runtime_status != 'running':
        return 'starting', 'Avvio del runtime IB Gateway.'
    for line in reversed((logs.get('ibc') or logs.get('launcher') or '').splitlines()):
        if 'Login has completed' in line:
            return 'api', 'Login completato. Verifica della TWS API.'
        if 'Re-login after second factor authentication timeout' in line:
            return 'login', 'Tempo per la 2FA scaduto. Verifica il login IB Gateway.'
        if 'Second Factor Authentication initiated' in line:
            return 'two_factor', 'Autenticazione a due fattori richiesta. Approva la richiesta sul tuo dispositivo.'
    return 'login', 'Login IB Gateway in corso. In attesa di autenticazione.'