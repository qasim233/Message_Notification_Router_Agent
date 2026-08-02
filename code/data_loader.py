import os
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
import pandas as pd
from datetime import datetime, time
import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class UserProfile:
    user_id: str
    do_not_disturb_window: str
    start_hour: int
    start_minute: int
    end_hour: int
    end_minute: int
    messages_opened_30d: int
    messages_replied_30d: int
    notifications_dismissed_30d: int
    messages_reported_30d: int

@dataclass
class GroupProfile:
    group_id: str
    group_name: str
    group_type: str
    member_count: int
    admin_count: int
    created_at: datetime
    messages_30d: int

@dataclass
class MembershipRecord:
    group_id: str
    user_id: str
    role: str
    joined_at: datetime
    messages_sent_30d: int
    messages_read_30d: int
    replies_sent_30d: int
    notifications_dismissed_30d: int
    group_muted_by_user: bool

@dataclass
class BusinessProfile:
    business_id: str
    display_name: str
    brand_name: str
    category: str
    verified: bool
    official_domain: str
    domain_used_by_sender: str
    account_age_days: int
    messages_sent_30d: int
    user_reports_30d: int
    domain_used_by_sender_age_days: int

@dataclass
class BusinessRelation:
    user_id: str
    business_id: str
    why_user_knows_account: str
    last_activity_at: Optional[datetime]
    allows_promotions: bool
    promotions_opted_out_at: Optional[datetime]
    activity_count_180d: int
    messages_opened_30d: int
    messages_dismissed_30d: int
    messages_replied_30d: int
    last_reply_at: Optional[datetime]

@dataclass
class DailyStats:
    user_id: str
    date: str
    notifications_sent: int
    notifications_dismissed: int

def parse_time_str(time_str: str) -> tuple[int, int, int, int]:
    # e.g. "22:00-07:00"
    if not isinstance(time_str, str) or '-' not in time_str:
        return 0, 0, 0, 0
    try:
        start, end = time_str.split('-')
        sh, sm = map(int, start.split(':'))
        eh, em = map(int, end.split(':'))
        return sh, sm, eh, em
    except Exception:
        return 0, 0, 0, 0

class DataLoader:
    def __init__(self, dataset_dir: str = 'dataset'):
        self.dataset_dir = dataset_dir
        self.users: Dict[str, UserProfile] = {}
        self.groups: Dict[str, GroupProfile] = {}
        self.group_members: Dict[str, Dict[str, MembershipRecord]] = {} # group_id -> {user_id -> MembershipRecord}
        self.group_admins: Dict[str, List[str]] = {} # group_id -> [admin_user_ids]
        self.businesses: Dict[str, BusinessProfile] = {}
        self.user_business_relations: Dict[str, Dict[str, BusinessRelation]] = {} # user_id -> {business_id -> BusinessRelation}
        self.daily_stats: Dict[str, List[DailyStats]] = {} # user_id -> [DailyStats]
        
        self.messages_df: Optional[pd.DataFrame] = None
        self.message_history_df: Optional[pd.DataFrame] = None
        self.message_events_df: Optional[pd.DataFrame] = None
        self.images_df: Optional[pd.DataFrame] = None
        self.voice_notes_df: Optional[pd.DataFrame] = None
        self.sample_messages_df: Optional[pd.DataFrame] = None
        self.output_df: Optional[pd.DataFrame] = None
        
    def _read_csv(self, filename: str) -> pd.DataFrame:
        path = os.path.join(self.dataset_dir, filename)
        if os.path.exists(path):
            return pd.read_csv(path)
        logger.warning(f"File not found: {path}")
        return pd.DataFrame()

    def _parse_dt(self, val: Any) -> Optional[datetime]:
        if pd.isna(val):
            return None
        try:
            return pd.to_datetime(val)
        except Exception:
            return None
            
    def load_all(self):
        logger.info("Loading datasets...")
        
        # Load Users
        users_df = self._read_csv('users.csv')
        for _, row in users_df.iterrows():
            uid = str(row.get('user_id', ''))
            if not uid or uid == 'nan': continue
            dnd = str(row.get('do_not_disturb_window', ''))
            sh, sm, eh, em = parse_time_str(dnd)
            self.users[uid] = UserProfile(
                user_id=uid,
                do_not_disturb_window=dnd,
                start_hour=sh,
                start_minute=sm,
                end_hour=eh,
                end_minute=em,
                messages_opened_30d=int(row.get('messages_opened_30d', 0) if pd.notna(row.get('messages_opened_30d')) else 0),
                messages_replied_30d=int(row.get('messages_replied_30d', 0) if pd.notna(row.get('messages_replied_30d')) else 0),
                notifications_dismissed_30d=int(row.get('notifications_dismissed_30d', 0) if pd.notna(row.get('notifications_dismissed_30d')) else 0),
                messages_reported_30d=int(row.get('messages_reported_30d', 0) if pd.notna(row.get('messages_reported_30d')) else 0)
            )
            
        # Load Groups
        groups_df = self._read_csv('groups.csv')
        for _, row in groups_df.iterrows():
            gid = str(row.get('group_id', ''))
            if not gid or gid == 'nan': continue
            self.groups[gid] = GroupProfile(
                group_id=gid,
                group_name=str(row.get('group_name', '')),
                group_type=str(row.get('group_type', '')),
                member_count=int(row.get('member_count', 0) if pd.notna(row.get('member_count')) else 0),
                admin_count=int(row.get('admin_count', 0) if pd.notna(row.get('admin_count')) else 0),
                created_at=self._parse_dt(row.get('created_at')) or datetime.min,
                messages_30d=int(row.get('messages_30d', 0) if pd.notna(row.get('messages_30d')) else 0)
            )
            
        # Load Group Members
        members_df = self._read_csv('group_members.csv')
        for _, row in members_df.iterrows():
            gid = str(row.get('group_id', ''))
            uid = str(row.get('user_id', ''))
            if not gid or not uid or gid == 'nan' or uid == 'nan': continue
            
            role = str(row.get('role', 'member'))
            
            if gid not in self.group_members:
                self.group_members[gid] = {}
            if gid not in self.group_admins:
                self.group_admins[gid] = []
                
            self.group_members[gid][uid] = MembershipRecord(
                group_id=gid,
                user_id=uid,
                role=role,
                joined_at=self._parse_dt(row.get('joined_at')) or datetime.min,
                messages_sent_30d=int(row.get('messages_sent_30d', 0) if pd.notna(row.get('messages_sent_30d')) else 0),
                messages_read_30d=int(row.get('messages_read_30d', 0) if pd.notna(row.get('messages_read_30d')) else 0),
                replies_sent_30d=int(row.get('replies_sent_30d', 0) if pd.notna(row.get('replies_sent_30d')) else 0),
                notifications_dismissed_30d=int(row.get('notifications_dismissed_30d', 0) if pd.notna(row.get('notifications_dismissed_30d')) else 0),
                group_muted_by_user=bool(row.get('group_muted_by_user', False))
            )
            if role.lower() == 'admin':
                self.group_admins[gid].append(uid)
                
        # Load Businesses
        biz_df = self._read_csv('business_accounts.csv')
        for _, row in biz_df.iterrows():
            bid = str(row.get('business_id', ''))
            if not bid or bid == 'nan': continue
            self.businesses[bid] = BusinessProfile(
                business_id=bid,
                display_name=str(row.get('display_name', '')),
                brand_name=str(row.get('brand_name', '')),
                category=str(row.get('category', '')),
                verified=bool(row.get('verified', False)),
                official_domain=str(row.get('official_domain', '')),
                domain_used_by_sender=str(row.get('domain_used_by_sender', '')),
                account_age_days=int(row.get('account_age_days', 0) if pd.notna(row.get('account_age_days')) else 0),
                messages_sent_30d=int(row.get('messages_sent_30d', 0) if pd.notna(row.get('messages_sent_30d')) else 0),
                user_reports_30d=int(row.get('user_reports_30d', 0) if pd.notna(row.get('user_reports_30d')) else 0),
                domain_used_by_sender_age_days=int(row.get('domain_used_by_sender_age_days', 0) if pd.notna(row.get('domain_used_by_sender_age_days')) else 0)
            )
            
        # Load User Business History
        ubh_df = self._read_csv('user_business_history.csv')
        for _, row in ubh_df.iterrows():
            uid = str(row.get('user_id', ''))
            bid = str(row.get('business_id', ''))
            if not uid or not bid or uid == 'nan' or bid == 'nan': continue
            
            if uid not in self.user_business_relations:
                self.user_business_relations[uid] = {}
                
            self.user_business_relations[uid][bid] = BusinessRelation(
                user_id=uid,
                business_id=bid,
                why_user_knows_account=str(row.get('why_user_knows_account', '')),
                last_activity_at=self._parse_dt(row.get('last_activity_at')),
                allows_promotions=bool(row.get('allows_promotions', True)),
                promotions_opted_out_at=self._parse_dt(row.get('promotions_opted_out_at')),
                activity_count_180d=int(row.get('activity_count_180d', 0) if pd.notna(row.get('activity_count_180d')) else 0),
                messages_opened_30d=int(row.get('messages_opened_30d', 0) if pd.notna(row.get('messages_opened_30d')) else 0),
                messages_dismissed_30d=int(row.get('messages_dismissed_30d', 0) if pd.notna(row.get('messages_dismissed_30d')) else 0),
                messages_replied_30d=int(row.get('messages_replied_30d', 0) if pd.notna(row.get('messages_replied_30d')) else 0),
                last_reply_at=self._parse_dt(row.get('last_reply_at'))
            )
            
        # Load Daily Notification Summary
        dns_df = self._read_csv('daily_notification_summary.csv')
        for _, row in dns_df.iterrows():
            uid = str(row.get('user_id', ''))
            if not uid or uid == 'nan': continue
            
            if uid not in self.daily_stats:
                self.daily_stats[uid] = []
                
            self.daily_stats[uid].append(DailyStats(
                user_id=uid,
                date=str(row.get('date', '')),
                notifications_sent=int(row.get('notifications_sent', 0) if pd.notna(row.get('notifications_sent')) else 0),
                notifications_dismissed=int(row.get('notifications_dismissed', 0) if pd.notna(row.get('notifications_dismissed')) else 0)
            ))
            
        # Load remaining raw dataframes
        self.messages_df = self._read_csv('messages.csv')
        if not self.messages_df.empty and 'created_at' in self.messages_df.columns:
            self.messages_df['created_at'] = pd.to_datetime(self.messages_df['created_at'], errors='coerce')
            
        self.message_history_df = self._read_csv('message_history.csv')
        if not self.message_history_df.empty and 'created_at' in self.message_history_df.columns:
            self.message_history_df['created_at'] = pd.to_datetime(self.message_history_df['created_at'], errors='coerce')
            
        self.message_events_df = self._read_csv('message_events.csv')
        self.images_df = self._read_csv('images.csv')
        self.voice_notes_df = self._read_csv('voice_notes.csv')
        self.sample_messages_df = self._read_csv('sample_messages.csv')
        self.output_df = self._read_csv('output.csv')
        
        logger.info("Datasets loaded successfully.")

    def is_in_dnd(self, user_id: str, timestamp: datetime) -> bool:
        if pd.isna(timestamp):
            return False
        if user_id not in self.users:
            return False
        user = self.users[user_id]
        if not user.do_not_disturb_window or pd.isna(user.do_not_disturb_window) or user.do_not_disturb_window == 'nan':
            return False
            
        try:
            msg_time = timestamp.time()
            start_time = time(user.start_hour, user.start_minute)
            end_time = time(user.end_hour, user.end_minute)
            
            if start_time < end_time:
                return start_time <= msg_time <= end_time
            else:
                # crosses midnight
                return msg_time >= start_time or msg_time <= end_time
        except Exception:
            return False

    def get_user_admins(self, group_id: str) -> List[str]:
        return self.group_admins.get(group_id, [])

    def get_user_membership(self, user_id: str, group_id: str) -> Optional[MembershipRecord]:
        return self.group_members.get(group_id, {}).get(user_id)
        
    def get_user(self, user_id: str) -> Optional[UserProfile]:
        return self.users.get(user_id)
        
    def get_group(self, group_id: str) -> Optional[GroupProfile]:
        return self.groups.get(group_id)
        
    def get_business(self, business_id: str) -> Optional[BusinessProfile]:
        return self.businesses.get(business_id)
        
    def get_business_relation(self, user_id: str, business_id: str) -> Optional[BusinessRelation]:
        return self.user_business_relations.get(user_id, {}).get(business_id)
