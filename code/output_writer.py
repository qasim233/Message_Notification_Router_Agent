import csv
import logging
from typing import List

logger = logging.getLogger(__name__)

def write_output(results: List[dict], output_path: str) -> None:
    """
    Write results to a CSV file.
    results is a list of dicts with keys: 
    message_id, action, message_type, reason, confidence, evidence_message_ids
    """
    fieldnames = ['message_id', 'action', 'message_type', 'reason', 'confidence', 'evidence_message_ids']
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({
                'message_id': row.get('message_id', ''),
                'action': row.get('action', ''),
                'message_type': row.get('message_type', ''),
                'reason': row.get('reason', '').replace('\n', ' ').replace('\r', '').strip(),
                'confidence': f"{float(row.get('confidence', 0.0)):.4f}",
                'evidence_message_ids': row.get('evidence_message_ids', 'none')
            })

def validate_output(output_path: str, expected_message_ids: List[str]) -> bool:
    """
    Validate the generated output.csv file.
    Returns True if valid, raises ValueError with details if not.
    """
    valid_actions = {'notify', 'digest', 'mute'}
    valid_message_types = {'personal', 'urgent', 'event', 'payment', 'business_update', 'promotion', 'greeting', 'forward', 'spam', 'scam', 'unknown'}
    
    seen_ids = set()
    try:
        with open(output_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            
            if len(rows) != len(expected_message_ids):
                raise ValueError(f"Expected {len(expected_message_ids)} rows, got {len(rows)}")
                
            for i, row in enumerate(rows):
                msg_id = row.get('message_id')
                if not msg_id:
                    raise ValueError(f"Row {i} missing message_id")
                seen_ids.add(msg_id)
                
                action = row.get('action')
                if action not in valid_actions:
                    raise ValueError(f"Invalid action {action} for message_id {msg_id}")
                    
                msg_type = row.get('message_type')
                if msg_type not in valid_message_types:
                    raise ValueError(f"Invalid message_type {msg_type} for message_id {msg_id}")
                    
                try:
                    conf = float(row.get('confidence', -1))
                except ValueError:
                    raise ValueError(f"Confidence is not a float for message_id {msg_id}")
                    
                if not (0.0 <= conf <= 1.0):
                    raise ValueError(f"Invalid confidence {conf} for message_id {msg_id}")
                    
                evidence = row.get('evidence_message_ids')
                if not evidence:
                    raise ValueError(f"Missing evidence_message_ids for message_id {msg_id}")
                    
        missing = set(expected_message_ids) - seen_ids
        if missing:
            raise ValueError(f"Missing expected message_ids: {missing}")
            
    except FileNotFoundError:
        raise ValueError(f"File not found: {output_path}")
    except Exception as e:
        raise ValueError(f"Validation failed: {str(e)}")
        
    return True
