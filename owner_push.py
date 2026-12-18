"""Maintain one Web Push identity per deployment database."""
import base64
from functools import lru_cache
from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric import ec

@lru_cache(maxsize=1)
def identity(db):
    collection = db()['owner_push_identity']
    selector = {'_id':'webpush-v1'}
    doc = collection.find_one(selector)
    if not doc:
        key = ec.generate_private_key(ec.SECP256R1())
        pem = key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption())
        collection.update_one(selector, {'$setOnInsert':{'pem':pem}}, upsert=True)
        doc = collection.find_one(selector)
    private = ser.load_pem_private_key(doc['pem'], password=None)
    point = private.public_key().public_bytes(ser.Encoding.X962,ser.PublicFormat.UncompressedPoint)
    return base64.urlsafe_b64encode(point).decode().rstrip('='),doc['pem']
