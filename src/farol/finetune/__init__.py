"""Pipeline de ajuste fino com QLoRA (RF04).

Produz os adaptadores que serão auditados pelas etapas (d) e (e). Este módulo
não mede vazamento: apenas treina, de forma instrumentada e reproduzível, os
modelos nos quais o vazamento será medido.
"""
